from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import errno
import ctypes
import json
from multiprocessing import get_context
from pathlib import Path
import os
import tempfile
import traceback
import unittest
from unittest.mock import patch

import asset_library
import director_budget
from director_budget import BudgetLedger, METRICS
from rig_errors import RigError, job_lock
from symlink_fixtures import symlink_or_skip


def quantities(value=0, **kwargs):
    result={key:value for key in METRICS};result.update(kwargs);return result


def reserve_child(args):
    root, revision, name = args
    try:
        receipt=BudgetLedger(root).reserve(operation_id=name,provider='local',estimate=quantities(provider_calls=6),
            retry_allowance=0,expected_revision=revision,idempotency_key=name,evidence=[])
        return receipt['state']
    except RigError as error:
        return error.report['code']


def acquire_lock_in_child(root):
    try:
        with job_lock(root):
            return None
    except RigError as error:
        return error.report['code'], error.report['retryable']


def die_before_publication(root):
    import os
    ledger=BudgetLedger(root)
    revision=ledger.snapshot()['sha256']
    ledger._publish=lambda state:os._exit(19)
    ledger.reserve(operation_id='interrupted',provider='local',estimate=quantities(provider_calls=3),
        retry_allowance=0,expected_revision=revision,idempotency_key='interrupted',evidence=[])


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.directory=Path(self.temp.name).resolve()
        self.root=self.directory/'ledger'
        self.ledger=BudgetLedger.create(self.root,quantities(100),provider_limits={'local':quantities(10)},currency='USD')
        path=self.directory/'usage.json';path.write_text('{"provider_calls":1,"origin":"test-accounting-event"}')
        self.proof=[self.ledger.retain_evidence(path)]

    def reserve(self, **kwargs):
        options=dict(operation_id='op',provider='local',estimate=quantities(provider_calls=2),retry_allowance=1,
            expected_revision=self.ledger.snapshot()['sha256'],idempotency_key='reserve',evidence=[])
        options.update(kwargs);return self.ledger.reserve(**options)

    def test_null_byte_in_ledger_name_never_publishes_the_shortened_name(self):
        before=sorted(self.directory.rglob('*'))
        for name in ('new\0tail','ledger\0tail'):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError,'null byte') as caught:
                    BudgetLedger.create(self.directory/name,quantities(1),currency='USD')
                self.assertNotIn(str(self.directory),str(caught.exception))
                self.assertEqual(sorted(self.directory.rglob('*')),before)

    def test_retries_reserved_and_duplicate_requests_return_original_receipt(self):
        before=self.ledger.snapshot()['sha256'];receipt=self.reserve()
        self.assertEqual(receipt['reserved']['provider_calls'],'4')
        self.assertEqual(self.reserve(expected_revision=before),receipt)
        with self.assertRaises(RigError):self.reserve(operation_id='different')
        with self.assertRaises(RigError):self.reserve(idempotency_key='second')

    def test_stale_revision_and_provider_bound_preserve_state(self):
        before=self.ledger.snapshot()['sha256'];self.reserve()
        current=self.ledger.snapshot()
        with self.assertRaisesRegex(RigError,'revision changed'):
            self.reserve(operation_id='other',idempotency_key='other',expected_revision=before)
        with self.assertRaisesRegex(RigError,'hard limits'):
            self.reserve(operation_id='other',idempotency_key='other',estimate=quantities(provider_calls=7),retry_allowance=0)
        self.assertEqual(self.ledger.snapshot(),current)

    def test_unknown_price_needs_policy_and_bounded_cap(self):
        with self.assertRaisesRegex(RigError,'Unknown-priced'):
            self.reserve(estimate=quantities(amount=None))
        receipt=self.reserve(estimate=quantities(amount=None),unknown_price=True,unknown_price_cap=2,evidence=self.proof)
        self.assertEqual(receipt['reserved']['amount'],'4')
        row=self.ledger.snapshot()['state']['reservations'][receipt['reservation_id']]
        self.assertTrue(row['unknown_price'])

    def test_uncertain_cannot_release_and_retry_consumption_is_retained(self):
        receipt=self.reserve();identifier=receipt['reservation_id']
        usage=quantities(provider_calls=1)
        uncertain=self.ledger.settle(identifier,usage=usage,outcome='uncertain',expected_revision=self.ledger.snapshot()['sha256'],idempotency_key='unknown',evidence=self.proof)
        self.assertEqual(uncertain['held']['provider_calls'],'3')
        with self.assertRaisesRegex(RigError,'cannot be released'):
            self.ledger.release(identifier,outcome='canceled-known',expected_revision=self.ledger.snapshot()['sha256'],idempotency_key='release',evidence=self.proof)
        final=self.ledger.settle(identifier,usage=quantities(provider_calls=1),outcome='failed',expected_revision=self.ledger.snapshot()['sha256'],idempotency_key='final',evidence=self.proof)
        self.assertEqual(final['spent']['provider_calls'],'2');self.assertEqual(final['held']['provider_calls'],'0')
        self.assertEqual(len(self.ledger.snapshot()['state']['reservations'][identifier]['attempts']),2)

    def test_unknown_usage_holds_full_unknown_dimensions(self):
        identifier=self.reserve()['reservation_id']
        receipt=self.ledger.settle(identifier,usage=quantities(provider_calls=None),outcome='uncertain',
            expected_revision=self.ledger.snapshot()['sha256'],idempotency_key='unknown',evidence=self.proof)
        self.assertEqual(receipt['held']['provider_calls'],'4')
        with self.assertRaises(RigError):
            self.ledger.settle(identifier,usage=quantities(provider_calls=None),outcome='complete',
                expected_revision=self.ledger.snapshot()['sha256'],idempotency_key='invalid',evidence=self.proof)

    def test_duplicate_settlement_cannot_charge_twice(self):
        identifier=self.reserve()['reservation_id'];revision=self.ledger.snapshot()['sha256']
        kwargs=dict(usage=quantities(provider_calls=1),outcome='complete',expected_revision=revision,idempotency_key='settle',evidence=self.proof)
        first=self.ledger.settle(identifier,**kwargs)
        self.assertEqual(self.ledger.settle(identifier,**kwargs),first)
        self.assertEqual(self.ledger.snapshot()['state']['reservations'][identifier]['spent']['provider_calls'],'1')

    def test_known_cancellation_releases_only_remainder(self):
        identifier=self.reserve()['reservation_id']
        self.ledger.settle(identifier,usage=quantities(provider_calls=1),outcome='retry',expected_revision=self.ledger.snapshot()['sha256'],idempotency_key='attempt',evidence=self.proof)
        receipt=self.ledger.release(identifier,outcome='canceled-known',expected_revision=self.ledger.snapshot()['sha256'],idempotency_key='cancel',evidence=self.proof)
        self.assertEqual(receipt['spent']['provider_calls'],'1')
        row=self.ledger.snapshot()['state']['reservations'][identifier]
        self.assertEqual(row['held']['provider_calls'],'0');self.assertEqual(row['state'],'released')

    def test_concurrent_reservations_never_overspend(self):
        revision=self.ledger.snapshot()['sha256']
        with ProcessPoolExecutor(max_workers=2) as pool:
            results=list(pool.map(reserve_child,[(str(self.root),revision,'first'),(str(self.root),revision,'second')]))
        self.assertEqual(results.count('reserved'),1,results)
        state=self.ledger.snapshot()['state']
        self.assertEqual(len(state['reservations']),1)
        self.assertEqual(sum(int(r['held']['provider_calls']) for r in state['reservations'].values()),6)

    def test_empty_lock_sidecar_excludes_another_process(self):
        root = self.directory / 'fresh-ledger'
        sidecar = self.directory / '.fresh-ledger.rig.lock'
        with ProcessPoolExecutor(max_workers=1, mp_context=get_context('spawn')) as pool:
            with job_lock(root):
                self.assertEqual(pool.submit(acquire_lock_in_child, root).result(timeout=10),
                                 ('RIG_BUSY', True))
            self.assertIsNone(pool.submit(acquire_lock_in_child, root).result(timeout=10))
        self.assertEqual(sidecar.stat().st_size, 0)

    def test_interrupted_writer_does_not_publish_partial_state(self):
        from multiprocessing import Process
        before=self.ledger.snapshot()
        child=Process(target=die_before_publication,args=(str(self.root),));child.start();child.join(10)
        self.assertEqual(child.exitcode,19)
        self.assertEqual(self.ledger.snapshot(),before)
        self.reserve()
        self.assertEqual(len(self.ledger.snapshot()['state']['reservations']),1)

    def test_tampered_history_and_evidence_are_rejected(self):
        self.reserve()
        path=sorted(self.root.glob('*.json'))[-1];path.write_text(path.read_text().replace('reserved','released',1))
        with self.assertRaises(RigError):self.ledger.snapshot()

    def test_evidence_bytes_are_preserved_and_verified(self):
        identifier=self.reserve()['reservation_id']
        self.ledger.settle(identifier,usage=quantities(),outcome='complete',expected_revision=self.ledger.snapshot()['sha256'],idempotency_key='done',evidence=self.proof)
        (self.root/self.proof[0]['path']).write_bytes(b'changed')
        with self.assertRaises(RigError):self.ledger.snapshot()

    def test_bad_inputs_and_symlink_destination_preserve_user_data(self):
        for value in [True,float('nan'),float('inf'),-1,'NaN']:
            with self.subTest(value=value),self.assertRaises(RigError):self.reserve(estimate=quantities(provider_calls=value))
        alias=self.directory/'alias'
        try:alias.symlink_to(self.root,target_is_directory=True)
        except OSError:self.skipTest('Symlink creation unavailable')
        with self.assertRaises(RigError):BudgetLedger(alias)

    def test_actual_overrun_is_recorded_and_blocks_more_work(self):
        identifier=self.reserve()['reservation_id']
        receipt=self.ledger.settle(identifier,usage=quantities(provider_calls=11),outcome='failed',
            expected_revision=self.ledger.snapshot()['sha256'],idempotency_key='overrun',evidence=self.proof)
        self.assertTrue(receipt['over_budget'])
        self.assertEqual(receipt['spent']['provider_calls'],'11')
        self.assertEqual(self.ledger.snapshot()['state']['reservations'][identifier]['spent']['provider_calls'],'11')
        with self.assertRaisesRegex(RigError,'hard limits'):
            self.reserve(operation_id='next',idempotency_key='next',estimate=quantities(provider_calls=1),retry_allowance=0)

    def test_cumulative_actual_overrun_retains_every_accepted_delta(self):
        identifier=self.reserve()['reservation_id']
        self.ledger.settle(identifier,usage=quantities(provider_calls=10**15),outcome='retry',
            expected_revision=self.ledger.snapshot()['sha256'],idempotency_key='large',evidence=self.proof)
        receipt=self.ledger.settle(identifier,usage=quantities(provider_calls=1),outcome='failed',
            expected_revision=self.ledger.snapshot()['sha256'],idempotency_key='last',evidence=self.proof)
        self.assertEqual(receipt['spent']['provider_calls'],str(10**15+1))
        reopened=BudgetLedger(self.root).snapshot()['state']
        self.assertEqual(reopened['revision'],3)
        self.assertEqual(len(reopened['reservations'][identifier]['attempts']),2)
        self.assertEqual(reopened['reservations'][identifier]['spent']['provider_calls'],str(10**15+1))
        with self.assertRaisesRegex(RigError,'hard limits'):
            self.reserve(operation_id='next',idempotency_key='next',estimate=quantities(provider_calls=1))

    def test_director_request_adapter_matches_strict_contract(self):
        import json
        from director_budget import execute
        from director_contracts import validate_method_result
        root=Path(__file__).resolve().parents[1]
        request=next(d for d in json.loads((root/'examples/director-contracts/contracts.json').read_text())
            if d.get('kind')=='director-request' and d.get('method')=='BudgetLedger.reserve')
        request['input']['expected_ledger_revision']=self.ledger.snapshot()['sha256']
        request['input']['retry_allowance']=0
        request['input']['rate_evidence']=[]
        request['context']['policy']['providers']=['local']
        usage=request['input']['estimated_bound'];usage['classification']='estimated';usage['currency']='USD'
        for key in METRICS:usage[key]={'value':0,'explanation':None}
        usage['provider_calls']['value']=1
        result=execute(self.ledger,request,evidence_root=root)
        validate_method_result('BudgetLedger.reserve',result,request)
        self.assertEqual(result['value']['state'],'reserved')
        self.assertEqual(result['value']['remaining']['max_provider_calls'],99)

    def adapter_request(self, **metrics):
        import json
        root=Path(__file__).resolve().parents[1]
        request=next(d for d in json.loads((root/'examples/director-contracts/contracts.json').read_text())
            if d.get('kind')=='director-request' and d.get('method')=='BudgetLedger.reserve')
        request['input'].update(expected_ledger_revision=self.ledger.snapshot()['sha256'], retry_allowance=0, rate_evidence=[])
        usage=request['input']['estimated_bound'];usage['classification']='estimated';usage['currency']='USD'
        for key in METRICS:usage[key]={'value':metrics.get(key,0),'explanation':None}
        request['context']['policy']['providers']=['local']
        return request

    def test_adapter_denied_paid_and_unlisted_provider_preserve_revision(self):
        from director_budget import execute
        for paid,providers,amount in [('deny',['local'],1),('deny',[],0),('deny',['local'],None)]:
            with self.subTest(paid=paid,providers=providers,amount=amount):
                request=self.adapter_request(amount=amount)
                if amount is None:
                    request['input']['estimated_bound']['amount']['explanation']='Unknown price'
                    request['input']['estimated_bound']['currency']=None
                request['context']['policy'].update(paid=paid,providers=providers)
                before=self.ledger.snapshot()
                with self.assertRaisesRegex(RigError,'request'):
                    execute(self.ledger,request,evidence_root=self.root)
                self.assertEqual(self.ledger.snapshot(),before)

    def assert_unsupported_adapter_preserves_ledger(self, request, evidence_root):
        if hasattr(os,'O_NOFOLLOW') and os.open in os.supports_dir_fd:
            return False
        from director_budget import execute
        before=self.ledger.snapshot()
        with self.assertRaises(RigError) as caught:
            execute(self.ledger,request,evidence_root=evidence_root)
        self.assertEqual(caught.exception.report['code'],'DIRECTOR_PLATFORM')
        self.assertEqual(self.ledger.snapshot(),before)
        return True

    def test_adapter_allows_explicit_bounded_paid_work_with_evidence(self):
        from director_budget import execute
        request=self.adapter_request(amount=1)
        proof=self.proof[0]
        reference=dict(artifact_id='rate-proof',kind='accounting-proof',schema_version=1,semantic_version='1.0.0',
            path=proof['path'],sha256=proof['sha256'],byte_size=(self.root/proof['path']).stat().st_size,
            media_type='application/json',provenance_ref=None,fixture=True,dependencies=[])
        request['context']['policy'].update(paid='bounded',policy_ref=reference)
        request['context']['budget_reservation_id']='outer-authorization'
        request['input']['rate_evidence']=[reference]
        if self.assert_unsupported_adapter_preserves_ledger(request,self.root):return
        result=execute(self.ledger,request,evidence_root=self.root)
        self.assertEqual(result['value']['state'],'reserved')
        row=next(iter(self.ledger.snapshot()['state']['reservations'].values()))
        self.assertEqual(row['reserved']['amount'],'1')

    def test_adapter_owned_staging_handles_symlinked_system_temp(self):
        from unittest.mock import patch
        from director_budget import execute
        target=self.directory/'private-temp';target.mkdir()
        alias=self.directory/'system-temp'
        symlink_or_skip(self,alias,target,target_is_directory=True)
        proof=self.proof[0]
        original=(self.root/proof['path']).read_bytes()
        reference=dict(artifact_id='rate-proof',kind='accounting-proof',schema_version=1,semantic_version='1.0.0',
            path=proof['path'],sha256=proof['sha256'],byte_size=len(original),
            media_type='application/json',provenance_ref=None,fixture=True,dependencies=[])
        request=self.adapter_request()
        request['input']['rate_evidence']=[reference]
        with patch.object(tempfile,'tempdir',str(alias)):
            if self.assert_unsupported_adapter_preserves_ledger(request,self.root):
                self.assertEqual(list(target.iterdir()),[])
                return
            result=execute(self.ledger,request,evidence_root=self.root)
        self.assertEqual(result['value']['state'],'reserved')
        retained=result['value']['evidence'][0]
        self.assertEqual(retained['sha256'],proof['sha256'])
        self.assertEqual((self.root/retained['path']).read_bytes(),original)
        self.assertEqual(list(target.iterdir()),[])

    def test_adapter_owned_staging_unsupported_secure_reads_fail_closed(self):
        from unittest.mock import patch
        with patch.object(os,'supports_dir_fd',set()):
            self.test_adapter_owned_staging_handles_symlinked_system_temp()

    def test_adapter_large_storage_and_call_limits_have_valid_result(self):
        from director_budget import execute
        self.ledger=BudgetLedger.create(self.directory/'large',quantities(3_000_000_000),
            provider_limits={'local':quantities(3_000_000_000)},currency='USD')
        result=execute(self.ledger,self.adapter_request(),evidence_root=self.root)
        self.assertEqual(result['value']['remaining']['max_storage_bytes'],3_000_000_000)
        self.assertEqual(result['value']['remaining']['max_provider_calls'],3_000_000_000)
        self.assertEqual(self.ledger.snapshot()['state']['revision'],1)

    def test_precise_reservation_aggregate_and_settlement(self):
        from decimal import localcontext
        value='1.00000000000000000000000000001'
        with localcontext() as context:
            context.prec=6  # Host application precision must not affect accounting.
            receipt=self.reserve(estimate=quantities(amount=value),retry_allowance=0,evidence=self.proof)
            self.assertEqual(receipt['reserved']['amount'],value)
            self.ledger.settle(receipt['reservation_id'],usage=quantities(amount=value),outcome='complete',
                expected_revision=self.ledger.snapshot()['sha256'],idempotency_key='precise',evidence=self.proof)
            self.assertEqual(self.ledger.snapshot()['state']['reservations'][receipt['reservation_id']]['spent']['amount'],value)
        ledger=BudgetLedger.create(self.directory/'exact',quantities(amount=1),
            provider_limits={'local':quantities(amount=1)},currency='USD')
        proof=[ledger.retain_evidence(self.root/self.proof[0]['path'])]
        for index,amount in enumerate(['0.5','0.50000000000000000000000000001']):
            options=dict(operation_id='op'+str(index),provider='local',estimate=quantities(amount=amount),
                retry_allowance=0,expected_revision=ledger.snapshot()['sha256'],idempotency_key='key'+str(index),evidence=proof)
            if index:
                before=ledger.snapshot()
                with self.assertRaisesRegex(RigError,'hard limits'):ledger.reserve(**options)
                self.assertEqual(ledger.snapshot(),before)
            else:ledger.reserve(**options)

    def test_decimal_scale_bound_and_unknown_zero_cap_fail_without_mutation(self):
        before=self.ledger.snapshot()
        for options in [dict(estimate=quantities(amount='1e-65'),evidence=self.proof),
                        dict(estimate=quantities(amount=None),unknown_price=True,unknown_price_cap=0,evidence=[]),
                        dict(estimate=quantities(amount=0),unknown_price=True,evidence=[])]:
            with self.assertRaises(RigError):self.reserve(**options)
            self.assertEqual(self.ledger.snapshot(),before)

    def test_strict_settle_release_adapters_preserve_fixture_evidence(self):
        import json
        from director_budget import execute
        from director_contracts import validate_method_result
        root=Path(__file__).resolve().parents[1]
        docs=json.loads((root/'examples/director-contracts/contracts.json').read_text())
        identifier=self.reserve()['reservation_id']
        reference=dict(artifact_id='usage-proof',kind='accounting-proof',schema_version=1,semantic_version='1.0.0',
            path=self.proof[0]['path'],sha256=self.proof[0]['sha256'],byte_size=(self.root/self.proof[0]['path']).stat().st_size,
            media_type='application/json',provenance_ref=None,fixture=True,dependencies=[])
        settle=next(d for d in docs if d.get('kind')=='director-request' and d.get('method')=='BudgetLedger.settle')
        settle['context']['idempotency_key']='settle-context'
        settle['input'].update(reservation_id=identifier,expected_ledger_revision=self.ledger.snapshot()['sha256'],outcome='uncertain',evidence=[reference])
        usage=settle['input']['actual_usage'];usage['classification']='actual';usage['currency']='USD'
        for key in METRICS:usage[key]={'value':0,'explanation':None}
        usage['provider_calls']['value']=1
        if self.assert_unsupported_adapter_preserves_ledger(settle,self.root):return
        result=execute(self.ledger,settle,evidence_root=self.root)
        validate_method_result('BudgetLedger.settle',result,settle)
        self.assertEqual(result['value']['state'],'uncertain')
        self.assertTrue(result['value']['evidence'][0]['fixture'])
        release=next(d for d in docs if d.get('kind')=='director-request' and d.get('method')=='BudgetLedger.release')
        release['context']['idempotency_key']='release-context'
        release['input'].update(reservation_id=identifier,expected_ledger_revision=self.ledger.snapshot()['sha256'],evidence=[reference])
        with self.assertRaisesRegex(RigError,'cannot be released'):execute(self.ledger,release,evidence_root=self.root)


class PathFreeFailureTests(unittest.TestCase):
    """A file that cannot be read or saved is a typed error without a local path."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.private = Path(temporary.name).resolve() / 'private-marker'
        self.private.mkdir()
        self.root = self.private / 'ledger'
        self.ledger = BudgetLedger.create(self.root, quantities(100),
                                          provider_limits={'local': quantities(10)}, currency='USD')
        self.source = self.private / 'usage.json'
        self.source.write_text('{"provider_calls":1}')
        self.proof = self.ledger.retain_evidence(self.source)
        self.evidence = self.root / self.proof['path']
        self.reserve = dict(operation_id='op', provider='local', estimate=quantities(provider_calls=1),
                            retry_allowance=0, expected_revision=self.ledger.snapshot()['sha256'],
                            idempotency_key='reserve', evidence=[self.proof])

    def host(self, number, path=None):
        """The error a host raises, with the full path in its text."""
        return OSError(number, os.strerror(number), str(path or self.private / 'usage.json'))

    def missing_reason(self, path):
        with self.assertRaises(FileNotFoundError) as caught:
            path.lstat()
        return self.native_reason(caught.exception)

    @staticmethod
    def native_reason(error):
        if hasattr(error, 'winerror'):
            return ctypes.FormatError(error.winerror).strip()
        return os.strerror(error.errno)

    def assert_path_free(self, code, operation, *, asset=None, reason=None):
        try:
            operation()
        except RigError as error:
            shown = [str(error), json.dumps(error.report), ''.join(traceback.format_exception(error))]
            self.assertEqual((error.report['code'], error.report['stage'], error.report['asset']),
                             ('DIRECTOR_BUDGET_' + code, 'budget', asset))
            # A logger can print either one, even where a traceback hides it.
            self.assertIsNone(error.__cause__)
            self.assertIsNone(error.__context__)
        else:
            self.fail('The operation must fail')
        for text in shown:
            self.assertNotIn('private-marker', text)
            self.assertNotIn(self.private.parent.name, text)
        if asset:
            self.assertIn(asset, shown[0])
        if reason:
            self.assertIn(os.strerror(reason) if type(reason) is int else reason, shown[0])

    def test_unreadable_source_evidence_names_only_the_file(self):
        def retain(path):
            return lambda: self.ledger.retain_evidence(path)
        for path in (self.private / 'absent.json', self.private / 'absent' / 'usage.json'):
            with self.subTest(asset=path.name):
                self.assert_path_free('SOURCE', retain(path), asset=path.name, reason=self.missing_reason(path))
        (self.private / 'folder').mkdir()
        self.assert_path_free('SOURCE', retain(self.private / 'folder'), asset='folder')
        (self.private / 'empty.json').touch()
        self.assert_path_free('SOURCE', retain(self.private / 'empty.json'), asset='empty.json', reason='nonempty')
        self.assert_path_free('SOURCE', retain(str(self.private) + '\0/usage.json'), asset='usage.json', reason='Invalid file path')
        self.assert_path_free('SOURCE', retain(None), reason='Invalid file path')
        for number in (errno.EACCES, errno.ELOOP, errno.EIO):
            with self.subTest(number=number), patch('director_budget._read_source_bytes', side_effect=self.host(number)):
                self.assert_path_free('SOURCE', retain(self.source), asset='usage.json', reason=number)
        self.assertEqual(self.ledger.retain_evidence(self.source), self.proof)

    if os.name == 'posix':  # Creating a link can need a privilege on Windows.
        def test_snapshot_and_owner_links_are_storage_errors(self):
            entry = next(self.root.glob('*.json'))
            saved = entry.read_bytes()
            entry.unlink()
            for target in (self.source, self.private / 'missing'):
                with self.subTest(file='snapshot', target=target.name):
                    entry.symlink_to(target)
                    try:
                        self.assert_path_free('STORAGE', self.ledger.snapshot, asset=entry.name, reason='link')
                    finally:
                        entry.unlink()
            entry.write_bytes(saved)

            owner = self.private / director_budget.NATIVE_OWNER_FILE
            for target in (self.source, self.private / 'missing'):
                owner.symlink_to(target)
                operations = (
                    lambda: director_budget._read_native_owner(owner),
                    lambda: director_budget._native_owner_binding(self.private, self.root, 'genesis', create=True),
                    lambda: director_budget._native_owner_binding(self.private, self.root, 'genesis', create=False),
                    lambda: director_budget.reject_legacy_budget_rollback(self.private, {'run_id': 'run'}),
                )
                for operation in operations:
                    with self.subTest(file='owner', target=target.name, operation=operation):
                        self.assert_path_free('STORAGE', operation, asset=owner.name, reason='link')
                owner.unlink()

        def test_a_link_to_itself_is_refused_for_every_file(self):
            loop = self.private / 'loop.json'
            loop.symlink_to(loop)
            self.assert_path_free('SOURCE', lambda: self.ledger.retain_evidence(loop), asset='loop.json', reason='symlinks')
            self.assert_path_free('SOURCE', lambda: self.ledger.retain_evidence(loop / 'usage.json'), asset='usage.json')
            self.ledger.reserve(**self.reserve)
            self.evidence.unlink()
            self.evidence.symlink_to(self.evidence)
            self.assert_path_free('STORAGE', self.ledger.snapshot, asset=self.proof['path'], reason='symlinks')

    def test_a_network_share_does_not_show_its_server(self):
        for path, name in (('\\\\private-marker\\share\\usage.json', 'usage.json'),
                           ('\\\\?\\UNC\\private-marker\\share\\usage.json', 'usage.json'),
                           ('//private-marker/share/usage.json', 'usage.json'),
                           ('\\\\private-marker\\share', None), ('\\\\private-marker', None),
                           ('\\\\.\\UNC\\private-marker', None), ('//private-marker/private-marker/', None)):
            with self.subTest(path=path), \
                    patch('director_budget._read_source_bytes', side_effect=self.host(errno.ENOENT, path)):
                self.assert_path_free('SOURCE', lambda: self.ledger.retain_evidence(path), asset=name, reason=errno.ENOENT)

    def test_device_share_root_with_dots_never_names_share(self):
        for path, name in ((r'\\.\UNC\private-marker\secret-share\.', None),
                           (r'\\?\UNC\private-marker\secret-share\.\.', None),
                           (r'\\.\UNC\private-marker\secret-share\.\usage.json', 'usage.json')):
            with self.subTest(path=path), patch('director_budget._read_source_bytes', side_effect=self.host(errno.ENOENT)):
                try:
                    self.ledger.retain_evidence(path)
                except RigError as error:
                    self.assertEqual(error.report['asset'], name)
                    self.assertNotIn('secret-share', str(error))
                    self.assertNotIn('secret-share', json.dumps(error.report))
                else:
                    self.fail('The operation must fail')

    def test_wrappers_discard_callers_active_exception(self):
        for operation, code, asset in (
                (lambda: self.ledger.retain_evidence(self.private / 'absent'), 'SOURCE', 'absent'),
                (lambda: BudgetLedger.create(self.root, quantities()), 'STORAGE', None)):
            try:
                raise self.host(errno.ENOENT)
            except OSError:
                self.assert_path_free(code, operation, asset=asset)

    def test_windows_native_reason_is_more_specific_than_errno(self):
        failure = self.host(errno.EACCES)
        failure.winerror = 32
        with patch.object(ctypes, 'FormatError', create=True, return_value='Sharing violation.\r\n') as formatter, \
                patch('director_budget._read_source_bytes', side_effect=failure):
            self.assert_path_free('SOURCE', lambda: self.ledger.retain_evidence(self.source),
                                  asset='usage.json', reason='Sharing violation.')
        formatter.assert_called_once_with(32)

    def test_a_file_that_changes_while_it_is_read_is_refused(self):
        original = os.fdopen
        def growing(descriptor, *args, **kwargs):
            stream = original(descriptor, *args, **kwargs)
            read = stream.read
            class Growing:
                def __enter__(self): return self
                def __exit__(self, *details): stream.close()
                def fileno(self): return stream.fileno()
                def read(self, size):
                    with open(changed, 'ab') as writer:
                        writer.write(b' ')
                    return read(size)
            return Growing()
        for changed, operation, code, asset in (
                (self.source, lambda: self.ledger.retain_evidence(self.source), 'SOURCE', 'usage.json'),
                (self.evidence, lambda: self.ledger.reserve(**self.reserve), 'STORAGE', self.proof['path'])):
            snapshot = self.ledger.snapshot()
            with self.subTest(code=code), patch.object(self.ledger, 'snapshot', return_value=snapshot), \
                    patch.object(asset_library.os, 'fdopen', growing):
                self.assert_path_free(code, operation, asset=asset, reason='changed during bounded reading')

    def test_unreadable_ledger_files_name_only_the_ledger_entry(self):
        self.ledger.reserve(**self.reserve)
        entry = sorted(self.root.glob('*.json'))[-1]
        read = director_budget._read_source_bytes
        for path, asset in ((entry, entry.name), (self.evidence, self.proof['path'])):
            def denied(target, *args, **kwargs):
                if Path(target) == path:
                    raise self.host(errno.EACCES, path)
                return read(target, *args, **kwargs)
            with self.subTest(asset=asset), patch('director_budget._read_source_bytes', denied):
                self.assert_path_free('STORAGE', self.ledger.snapshot, asset=asset, reason=errno.EACCES)
        for method in ('is_dir', 'iterdir', 'stat'):
            with self.subTest(method=method), patch.object(Path, method, side_effect=self.host(errno.EACCES)):
                self.assert_path_free('STORAGE', self.ledger.snapshot, reason=errno.EACCES)
        kept = self.evidence.read_bytes()
        self.evidence.unlink()
        for operation in (self.ledger.snapshot, lambda: self.ledger.reserve(**self.reserve)):
            self.assert_path_free('STORAGE', operation, asset=self.proof['path'], reason=self.missing_reason(self.evidence))
        self.evidence.mkdir()
        self.assert_path_free('STORAGE', self.ledger.snapshot, asset=self.proof['path'])
        self.evidence.rmdir()
        self.evidence.write_bytes(kept)
        self.assertEqual(self.ledger.snapshot()['state']['revision'], 1)

    def test_snapshot_rejects_a_directory_at_a_revision_path(self):
        entry = next(self.root.glob('*.json'))
        entry.unlink()
        entry.mkdir()
        self.assert_path_free('STORAGE', self.ledger.snapshot, asset=entry.name, reason='regular file')

    def test_snapshot_names_a_revision_removed_after_listing(self):
        entry = next(self.root.glob('*.json'))
        entries = list(self.root.iterdir())
        absent = self.private / entry.name
        reason = self.missing_reason(absent)

        def remove_before_scan(path):
            self.assertEqual(path, self.root)
            entry.unlink()
            return iter(entries)

        with patch.object(Path, 'iterdir', remove_before_scan):
            self.assert_path_free('STORAGE', self.ledger.snapshot, asset=entry.name, reason=reason)

    def test_budget_file_metadata_failures_keep_the_asset(self):
        entry = next(self.root.glob('*.json'))
        owner = self.private / director_budget.NATIVE_OWNER_FILE
        stat_path = Path.stat
        for path, asset, operation in (
                (entry, entry.name, self.ledger.snapshot),
                (self.evidence, self.proof['path'], lambda: self.ledger.retain_evidence(self.source)),
                (owner, owner.name, lambda: director_budget._read_native_owner(owner)),
                (owner, owner.name,
                 lambda: director_budget._native_owner_binding(self.private, self.root, 'genesis', create=True))):
            def denied(target, *args, **kwargs):
                if target == path:
                    raise self.host(errno.EACCES, path)
                return stat_path(target, *args, **kwargs)

            with self.subTest(asset=asset, operation=operation), patch.object(Path, 'stat', denied):
                self.assert_path_free('STORAGE', operation, asset=asset, reason=errno.EACCES)

    def test_an_unreadable_owner_association_is_typed(self):
        name = director_budget.NATIVE_OWNER_FILE
        def reject():
            director_budget.reject_legacy_budget_rollback(self.private, {'run_id': 'run'})
        (self.private / name).mkdir()
        self.assert_path_free('STORAGE', reject, asset=name)
        missing = self.private / 'absent' / name
        self.assert_path_free('STORAGE', lambda: director_budget._read_native_owner(missing),
                              asset=name, reason=self.missing_reason(missing))

    def test_a_full_disk_keeps_its_reason_even_when_cleanup_fails(self):
        other = self.private / 'other.json'
        other.write_text('{"provider_calls":2}')
        operations = (lambda: self.ledger.retain_evidence(other), lambda: self.ledger.reserve(**self.reserve),
                      lambda: BudgetLedger.create(self.private / 'second', quantities()))
        before = self.ledger.snapshot()
        for operation in operations:
            for fault in ('director_budget.tempfile.mkstemp', 'director_budget.os.fsync'):
                with self.subTest(fault=fault), patch(fault, side_effect=self.host(errno.ENOSPC)), \
                        patch.object(Path, 'unlink', side_effect=self.host(errno.EACCES)):
                    self.assert_path_free('STORAGE', operation, reason=errno.ENOSPC)
        with patch('director_budget._rename_no_replace', side_effect=self.host(errno.ENOSPC)), \
                patch('os.rmdir', side_effect=self.host(errno.EBUSY)) as cleanup:
            self.assert_path_free('STORAGE', operations[2], reason=errno.ENOSPC)
        cleanup.assert_called()
        self.assertEqual(self.ledger.snapshot(), before)
        self.assertEqual(self.ledger.reserve(**self.reserve)['state'], 'reserved')

    def test_an_existing_ledger_is_never_replaced(self):
        before = self.ledger.snapshot()
        with tempfile.TemporaryDirectory(dir=self.private) as staging:
            with self.assertRaises(FileExistsError) as caught:
                director_budget._rename_no_replace(Path(staging), self.root)
        self.assert_path_free('STORAGE', lambda: BudgetLedger.create(self.root, quantities()),
                              reason=self.native_reason(caught.exception))
        self.assertEqual(self.ledger.snapshot(), before)
