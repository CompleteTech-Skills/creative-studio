"""Transactional continuity identity revisions, separate from native asset storage.

SQLite stores only continuity documents, draft/control history and version pins.
Native asset bytes and native approval receipts remain in their original owners.
No operation here performs geometry inspection, rendering or visual review.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import hashlib
import base64
import json
import os
from pathlib import Path
import sqlite3
import stat

from continuity_contracts import (MAX_BYTES, canonical_bytes, decode_json, digest, ID,
    references, read_reference_bytes, validate_document, verify_references)

MAX_RECORDS = 10000
MAX_DB_BYTES = 256 * 1024 * 1024


def _id(value):
    import re
    if not isinstance(value, str) or re.fullmatch(ID['pattern'], value) is None:
        raise ValueError('CONTINUITY_ID: invalid identifier')
    return value


def _existing_directory(path, label):
    """Resolve aliases to an existing directory without exposing its host path.

    Raising after the handler, not inside it, keeps the native exception and its
    filename out of ``__context__`` as well as out of the message. Symlink loops
    are RuntimeError before Python 3.13 and OSError from then on.
    """
    try:
        resolved = Path(path).resolve(strict=True)
        if resolved.is_dir():
            # Stat through the directory itself: statting its entry alone does
            # not require search permission on POSIX.
            os.stat(os.path.join(resolved, '.'))
            return resolved
    except (OSError, RuntimeError):
        pass
    raise ValueError(f'CONTINUITY_PATH: {label} must already exist as an accessible directory')


def _sha(value):
    import re
    if not isinstance(value, str) or re.fullmatch('[0-9a-f]{64}', value) is None:
        raise ValueError('CONTINUITY_HASH: expected exact SHA-256')
    return value


def _unpack(payload):
    return decode_json(payload)


class IdentityRegistry:
    """One local data-only database; explicit expected hashes guard every edit.

    Root and its ancestors must be trusted against arbitrary concurrent renaming.
    Leaf symlinks/nonregular databases are rejected, including broken symlinks.
    SQLite serializes writers and commits metadata/pin migrations atomically.
    """

    def __init__(self, path, *, asset_root):
        requested = Path(path)
        parent = _existing_directory(requested.parent, 'registry parent')
        self.path = parent / requested.name
        self.asset_root = _existing_directory(asset_root, 'asset root')
        created = self._claim_database_file()
        try:
            self.db = sqlite3.connect(self.path, timeout=5, isolation_level=None)
        except sqlite3.OperationalError:
            self.db = None
        if self.db is None:
            raise ValueError('CONTINUITY_PATH: registry database cannot be opened')
        # The constructor owns this handle until all initialization succeeds.
        # Transaction rollback alone does not close a sqlite3.Connection.
        try:
            application_id = self.db.execute('PRAGMA application_id').fetchone()[0]
            if not created and application_id != 0x48435431:
                raise ValueError('CONTINUITY_VERSION: existing file is not a continuity registry')
            if created:
                self.db.execute('PRAGMA application_id=1212372017')
            self.db.execute('PRAGMA trusted_schema=OFF')
            self.db.execute('PRAGMA foreign_keys=ON')
            self.db.execute('PRAGMA journal_mode=DELETE')
            self.db.execute('PRAGMA synchronous=FULL')
            # A bounded local metadata store; oversized growth fails atomically.
            page_size = self.db.execute('PRAGMA page_size').fetchone()[0]
            self.db.execute('PRAGMA max_page_count=' + str(MAX_DB_BYTES // page_size))
            with self._transaction():
                self.db.execute('CREATE TABLE IF NOT EXISTS meta (version TEXT NOT NULL)')
                rows = self.db.execute('SELECT version FROM meta').fetchall()
                if not rows:
                    self.db.execute('INSERT INTO meta VALUES (?)', ('1.0.0',))
                elif rows != [('1.0.0',)]:
                    raise ValueError('CONTINUITY_VERSION: incompatible registry format')
                self.db.execute('CREATE TABLE IF NOT EXISTS identities (id TEXT PRIMARY KEY, document BLOB NOT NULL, hash TEXT NOT NULL, selected TEXT)')
                self.db.execute('CREATE TABLE IF NOT EXISTS drafts (id TEXT PRIMARY KEY, identity_id TEXT NOT NULL REFERENCES identities(id), document BLOB NOT NULL, hash TEXT NOT NULL)')
                self.db.execute('CREATE TABLE IF NOT EXISTS contents (hash TEXT PRIMARY KEY, document BLOB NOT NULL)')
                self.db.execute('CREATE TABLE IF NOT EXISTS revisions (id TEXT PRIMARY KEY, identity_id TEXT NOT NULL REFERENCES identities(id), version TEXT NOT NULL, hash TEXT NOT NULL REFERENCES contents(hash), review BLOB NOT NULL, deprecated INTEGER NOT NULL DEFAULT 0, UNIQUE(identity_id, version))')
                self.db.execute('CREATE TABLE IF NOT EXISTS projects (id TEXT PRIMARY KEY, document BLOB NOT NULL, hash TEXT NOT NULL)')
                self.db.execute('CREATE TABLE IF NOT EXISTS history (sequence INTEGER PRIMARY KEY, action TEXT NOT NULL, subject TEXT NOT NULL, details BLOB NOT NULL)')
        except sqlite3.Error as exc:
            self.db.close()
            code = getattr(exc, 'sqlite_errorcode', None)
            if code is None or (code & 0xff) not in (sqlite3.SQLITE_READONLY, sqlite3.SQLITE_CANTOPEN, sqlite3.SQLITE_PERM):
                raise
        except BaseException:
            self.db.close()
            raise
        else:
            return
        raise ValueError('CONTINUITY_PATH: registry database cannot be accessed during initialization')

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _claim_database_file(self):
        """Admit a safe existing database or create an empty one; return created."""
        try:
            for candidate in (self.path, *self.path.parents):
                if candidate.is_symlink():
                    raise ValueError('CONTINUITY_PATH: registry paths cannot traverse symlinks')
            for suffix in ('-journal', '-wal', '-shm'):
                sidecar = Path(str(self.path) + suffix)
                if sidecar.is_symlink() or (sidecar.exists() and not sidecar.is_file()):
                    raise ValueError('CONTINUITY_PATH: unsafe SQLite sidecar')
            if self.path.exists():
                status = self.path.stat(follow_symlinks=False)
                if not stat.S_ISREG(status.st_mode) or status.st_size > MAX_DB_BYTES:
                    raise ValueError('CONTINUITY_LIMIT: invalid or oversized registry')
                return False
            descriptor = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.close(descriptor)
            return True
        except OSError as exc:
            # strerror describes the failure without the filename OSError carries.
            reason = exc.strerror or 'operating system error'
        raise ValueError(f'CONTINUITY_PATH: registry database cannot be accessed or created: {reason}')

    @contextmanager
    def _transaction(self):
        self.db.execute('BEGIN IMMEDIATE')
        try:
            yield
            self.db.execute('COMMIT')
        except BaseException:
            if self.db.in_transaction:
                self.db.execute('ROLLBACK')
            raise

    def _history(self, action, subject, details):
        count = self.db.execute('SELECT count(*) FROM history').fetchone()[0]
        if count >= MAX_RECORDS * 10:
            raise ValueError('CONTINUITY_LIMIT: history limit exceeded; export history, then archive only non-promotion events; retain all promote bindings')
        self.db.execute('INSERT INTO history(action,subject,details) VALUES (?,?,?)',
                        (action, subject, canonical_bytes(details)))

    _LIMIT_QUERIES = {
        'identities': 'SELECT count(*) FROM identities',
        'drafts': 'SELECT count(*) FROM drafts',
        'contents': 'SELECT count(*) FROM contents',
        'revisions': 'SELECT count(*) FROM revisions',
        'projects': 'SELECT count(*) FROM projects',
    }

    def _limit(self, table):
        if not isinstance(table, str) or table not in self._LIMIT_QUERIES:
            raise ValueError(f'CONTINUITY_LIMIT: unknown registry table {table!r}')
        if self.db.execute(self._LIMIT_QUERIES[table]).fetchone()[0] >= MAX_RECORDS:
            raise ValueError('CONTINUITY_LIMIT: too many registry records')

    def create_identity(self, document):
        document = validate_document(document, 'identity')
        if document['canonical_revision'] is not None or document['approval_status'] != 'unreviewed':
            raise ValueError('CONTINUITY_APPROVAL: new identity must be unreviewed without selected revision')
        verify_references(self.asset_root, document)
        identity_id = document['identity_id']
        encoded, checksum = canonical_bytes(document), digest(document)
        with self._transaction():
            old = self.db.execute('SELECT hash FROM identities WHERE id=?', (identity_id,)).fetchone()
            if old:
                if old[0] != checksum:
                    raise ValueError('CONTINUITY_IMMUTABLE: identity ID already holds different bytes')
                return checksum
            self._limit('identities')
            self.db.execute('INSERT INTO identities(id,document,hash) VALUES (?,?,?)', (identity_id, encoded, checksum))
            self._history('create-identity', identity_id, dict(sha256=checksum))
        return checksum

    def identity(self, identity_id):
        return self._identity(identity_id)

    def _identity(self, identity_id, *, verify_selected=True):
        row = self.db.execute('SELECT document,hash,selected FROM identities WHERE id=?', (_id(identity_id),)).fetchone()
        if not row:
            raise ValueError('CONTINUITY_REFERENCE: unknown identity')
        document = validate_document(_unpack(row[0]), 'identity')
        if digest(document) != row[1]:
            raise ValueError('CONTINUITY_HASH: corrupted identity document')
        if document['identity_id'] != identity_id:
            raise ValueError('CONTINUITY_REFERENCE: identity document disagrees with indexed identity')
        pin = None
        if row[2] is not None:
            selected = self.revision(row[2], verify=verify_selected)
            if selected['document']['identity_id'] != identity_id:
                raise ValueError('CONTINUITY_REFERENCE: selected revision belongs to another identity')
            pin = dict(identity_id=identity_id, revision_id=row[2],
                       semantic_version=selected['document']['semantic_version'], sha256=selected['sha256'])
        return dict(document=document, sha256=row[1], selected_revision=row[2], selected_pin=pin)

    def create_draft(self, draft_id, document):
        _id(draft_id)
        document = validate_document(document, 'revision')
        self._lineage(document)
        verify_references(self.asset_root, document)
        encoded, checksum = canonical_bytes(document), digest(document)
        with self._transaction():
            if self.db.execute('SELECT 1 FROM drafts WHERE id=?', (draft_id,)).fetchone():
                raise ValueError('CONTINUITY_CONFLICT: draft already exists')
            self._limit('drafts')
            self.db.execute('INSERT INTO drafts VALUES (?,?,?,?)', (draft_id, document['identity_id'], encoded, checksum))
            self._history('create-draft', draft_id, dict(sha256=checksum))
        return checksum

    def draft(self, draft_id):
        row = self.db.execute('SELECT document,hash FROM drafts WHERE id=?', (_id(draft_id),)).fetchone()
        if not row:
            raise ValueError('CONTINUITY_REFERENCE: unknown draft')
        document = _unpack(row[0])
        if digest(document) != row[1]:
            raise ValueError('CONTINUITY_HASH: corrupted draft')
        return dict(document=document, sha256=row[1])

    def update_draft(self, draft_id, document, *, expected_sha256):
        _sha(expected_sha256)
        document = validate_document(document, 'revision')
        self._lineage(document)
        verify_references(self.asset_root, document)
        encoded, checksum = canonical_bytes(document), digest(document)
        with self._transaction():
            old = self.draft(draft_id)
            if old['sha256'] != expected_sha256:
                raise ValueError('CONTINUITY_CONFLICT: stale draft edit')
            if old['document']['identity_id'] != document['identity_id']:
                raise ValueError('CONTINUITY_IDENTITY: draft cannot change logical identity')
            self.db.execute('UPDATE drafts SET document=?,hash=? WHERE id=?', (encoded, checksum, draft_id))
            self._history('update-draft', draft_id, dict(before_sha256=expected_sha256, after_sha256=checksum))
        return checksum

    def _lineage(self, document):
        identity = self._identity(document['identity_id'], verify_selected=False)['document']
        if identity['provenance']['fixture'] != document['source_provenance']['fixture']:
            raise ValueError('CONTINUITY_PROVENANCE: drafts must preserve logical identity fixture classification')
        parent = document['parent_revision_id']
        if parent is not None:
            previous = self.revision(parent)
            if previous['document']['identity_id'] != document['identity_id']:
                raise ValueError('CONTINUITY_IDENTITY: parent belongs to another identity')
            def version(value):
                return tuple(map(int, value.split('.')))
            if version(document['semantic_version']) <= version(previous['document']['semantic_version']):
                raise ValueError('CONTINUITY_VERSION: derived revision must advance semantic version')

    def promote(self, draft_id, *, expected_sha256, review, select=False, expected_selected_revision_id=None):
        """Freeze an explicitly reviewed draft. Submitted review is not an attestation.

        Synthetic receipts never approve. Exact receipt bytes and inspected native
        dependencies are reverified; fixture status is retained. This operation
        records an existing supplied decision, and does not mint visual approval.
        """
        _sha(expected_sha256)
        review = validate_document(review, 'review')
        if expected_selected_revision_id is not None:
            _id(expected_selected_revision_id)
        current = self.draft(draft_id)
        document, checksum = current['document'], current['sha256']
        if checksum != expected_sha256:
            raise ValueError('CONTINUITY_CONFLICT: stale promotion')
        if review['verdict'] != 'approved' or review['subject_sha256'] != checksum:
            raise ValueError('CONTINUITY_REVIEW: current explicit approval is required')
        if review['fixture'] != document['source_provenance']['fixture']:
            raise ValueError('CONTINUITY_REVIEW: source fixture classification must be preserved')
        if not document['reference_renders']:
            raise ValueError('CONTINUITY_REVIEW: explicit inspected reference renders are required')
        inspected = {(x['path'], x['sha256']) for x in review['inspected']}
        required = {(x['path'], x['sha256']) for x in [document['geometry'], *document['reference_renders']]}
        if not required <= inspected:
            raise ValueError('CONTINUITY_REVIEW: approval does not cover geometry and reference renders')
        verify_references(self.asset_root, document)
        verify_references(self.asset_root, review)
        # The native receipt is itself real, hash-pinned, and retained by its owner.
        # Only explicitly bound continuity receipts are accepted here. Native rig
        # approvals can be adapted by a future capability-tested review adapter.
        native_bytes = read_reference_bytes(self.asset_root, review['native_receipt'])
        native_record = decode_json(native_bytes)
        expected_record = {key: value for key, value in review.items() if key != 'native_receipt'}
        if native_record != expected_record:
            raise ValueError('CONTINUITY_REVIEW: supplied decision disagrees with retained native receipt')
        self._lineage(document)
        with self._transaction():
            # Re-read after obtaining the write lock so a concurrent draft edit
            # cannot promote bytes other than those actually verified above.
            latest = self.draft(draft_id)
            if select and self._identity(document['identity_id'], verify_selected=False)['selected_revision'] != expected_selected_revision_id:
                raise ValueError('CONTINUITY_CONFLICT: stale promotion selection')
            if latest['sha256'] != checksum:
                raise ValueError('CONTINUITY_CONFLICT: draft changed during promotion')
            old = self.db.execute('SELECT hash,deprecated FROM revisions WHERE id=?', (document['revision_id'],)).fetchone()
            if old:
                if old[0] != checksum:
                    raise ValueError('CONTINUITY_IMMUTABLE: revision ID reused with different bytes')
                if select and old[1]:
                    raise ValueError('CONTINUITY_DEPRECATED: cannot select deprecated revision')
                if select:
                    # Reuse retains the original immutable approval, not the
                    # newly supplied receipt. Verify that retained binding first.
                    self.revision(document['revision_id'])
                    self.db.execute('UPDATE identities SET selected=? WHERE id=?', (document['revision_id'], document['identity_id']))
                self.db.execute('DELETE FROM drafts WHERE id=?', (draft_id,))
                self._history('reuse-revision', document['revision_id'], dict(sha256=checksum, selected=select))
                return checksum
            self._limit('revisions')
            existing = self.db.execute('SELECT id FROM revisions WHERE identity_id=? AND version=?',
                (document['identity_id'], document['semantic_version'])).fetchone()
            if existing:
                raise ValueError('CONTINUITY_IMMUTABLE: identity semantic version already exists')
            self.db.execute('INSERT OR IGNORE INTO contents VALUES (?,?)', (checksum, canonical_bytes(document)))
            self.db.execute('INSERT INTO revisions(id,identity_id,version,hash,review) VALUES (?,?,?,?,?)',
                (document['revision_id'], document['identity_id'], document['semantic_version'], checksum, canonical_bytes(review)))
            if select:
                self.db.execute('UPDATE identities SET selected=? WHERE id=?', (document['revision_id'], document['identity_id']))
            self.db.execute('DELETE FROM drafts WHERE id=?', (draft_id,))
            self._history('promote', document['revision_id'], dict(identity_id=document['identity_id'], sha256=checksum,
                selected=select, review_sha256=digest(review), fixture=review['fixture'], production_artwork_approved=False))
        return checksum

    def revision(self, revision_id, *, verify=True):
        row = self.db.execute('SELECT r.hash,c.document,r.review,r.deprecated,r.identity_id,r.version FROM revisions r JOIN contents c ON r.hash=c.hash WHERE r.id=?',
                              (_id(revision_id),)).fetchone()
        if not row:
            raise ValueError('CONTINUITY_REFERENCE: unknown immutable revision')
        document = validate_document(_unpack(row[1]), 'revision')
        if digest(document) != row[0]:
            raise ValueError('CONTINUITY_HASH: corrupted immutable revision')
        if (document['revision_id'] != revision_id or document['identity_id'] != row[4]
                or document['semantic_version'] != row[5]):
            raise ValueError('CONTINUITY_REFERENCE: immutable document disagrees with indexed identity/version')
        review = validate_document(_unpack(row[2]), 'review')
        if (review['subject_sha256'] != row[0] or review['verdict'] != 'approved'
                or review['fixture'] != document['source_provenance']['fixture']):
            raise ValueError('CONTINUITY_REVIEW: corrupted approval binding')
        # Promotion history is append-only through this API and retains the
        # original exact decision digest, including during missing-file recovery.
        promoted = self.db.execute("SELECT details FROM history WHERE action='promote' AND subject=?",
                                   (revision_id,)).fetchall()
        binding = _unpack(promoted[0][0]) if len(promoted) == 1 else None
        if not isinstance(binding, dict) or binding.get('review_sha256') != digest(review):
            raise ValueError('CONTINUITY_REVIEW: decision disagrees with immutable promotion binding')
        if verify:
            verify_references(self.asset_root, document)
            verify_references(self.asset_root, review)
            retained = decode_json(read_reference_bytes(self.asset_root, review['native_receipt']))
            if retained != {key: value for key, value in review.items() if key != 'native_receipt'}:
                raise ValueError('CONTINUITY_REVIEW: decision disagrees with retained native receipt')
        return dict(document=document, sha256=row[0], review=review, deprecated=bool(row[3]),
                    production_artwork_approved=False)

    def select(self, identity_id, revision_id, *, expected_revision_id):
        """Pin/rollback the identity pointer without rewriting any revision."""
        revision = self.revision(revision_id)
        if revision['deprecated'] or revision['document']['identity_id'] != identity_id:
            raise ValueError('CONTINUITY_REFERENCE: cannot select deprecated/other-identity revision')
        with self._transaction():
            revision = self.revision(revision_id)
            if revision['deprecated']:
                raise ValueError('CONTINUITY_DEPRECATED: revision deprecated during selection')
            current = self._identity(identity_id, verify_selected=False)
            if current['selected_revision'] != expected_revision_id:
                raise ValueError('CONTINUITY_CONFLICT: stale identity selection')
            self.db.execute('UPDATE identities SET selected=? WHERE id=?', (revision_id, identity_id))
            self._history('select', identity_id, dict(before=expected_revision_id, after=revision_id))
        return revision['sha256']

    def deprecate(self, revision_id, *, expected_sha256, reason):
        _sha(expected_sha256)
        if not isinstance(reason, str) or not 1 <= len(reason) <= 4096:
            raise ValueError('CONTINUITY_REASON: deprecation requires a bounded reason')
        with self._transaction():
            revision = self.revision(revision_id)
            if revision['sha256'] != expected_sha256:
                raise ValueError('CONTINUITY_CONFLICT: stale deprecation')
            if revision['deprecated']:
                return
            self.db.execute('UPDATE revisions SET deprecated=1 WHERE id=?', (revision_id,))
            self._history('deprecate', revision_id, dict(sha256=expected_sha256, reason=reason))

    def compare(self, before_id, after_id):
        before, after = self.revision(before_id), self.revision(after_id)
        if before['document']['identity_id'] != after['document']['identity_id']:
            raise ValueError('CONTINUITY_IDENTITY: cannot compare revisions from different identities')
        changes = []
        def walk(a, b, path):
            if isinstance(a, dict) and isinstance(b, dict):
                for key in sorted(set(a) | set(b)):
                    walk(a.get(key), b.get(key), path + '/' + key)
            elif a != b:
                changes.append(dict(path=path, before=a, after=b))
        walk(before['document'], after['document'], '')
        return dict(before_sha256=before['sha256'], after_sha256=after['sha256'], changes=changes,
                    geometry_compared=False, visual_approval=False)

    def _validate_pins(self, bindings, *, allow_deprecated=False, verified=None):
        # Cache only within this operation; every later operation rereads payloads.
        if verified is None:
            verified = {}
        for instance in bindings['instances']:
            pin = instance['revision']
            revision_id = pin['revision_id']
            if revision_id not in verified:
                verified[revision_id] = self.revision(revision_id)
            revision = verified[revision_id]
            doc = revision['document']
            if (pin['identity_id'] != doc['identity_id'] or pin['semantic_version'] != doc['semantic_version']
                    or pin['sha256'] != revision['sha256']):
                raise ValueError('CONTINUITY_REFERENCE: instance pin disagrees with immutable revision')
            if revision['deprecated'] and not allow_deprecated:
                raise ValueError('CONTINUITY_DEPRECATED: cannot newly bind deprecated revision')

    def register_bindings(self, bindings):
        bindings = validate_document(bindings, 'bindings')
        checksum = digest(bindings)
        with self._transaction():
            self._validate_pins(bindings)
            verify_references(self.asset_root, bindings)
            if self.db.execute('SELECT 1 FROM projects WHERE id=?', (bindings['project_id'],)).fetchone():
                raise ValueError('CONTINUITY_CONFLICT: project bindings already registered')
            self._limit('projects')
            self.db.execute('INSERT INTO projects VALUES (?,?,?)', (bindings['project_id'], canonical_bytes(bindings), checksum))
            self._history('register-bindings', bindings['project_id'], dict(sha256=checksum))
        return checksum

    def bindings(self, project_id):
        return self._bindings(project_id)

    def _bindings(self, project_id, *, verified=None):
        row = self.db.execute('SELECT document,hash FROM projects WHERE id=?', (_id(project_id),)).fetchone()
        if not row:
            raise ValueError('CONTINUITY_REFERENCE: project bindings missing')
        document = validate_document(_unpack(row[0]), 'bindings')
        if digest(document) != row[1]:
            raise ValueError('CONTINUITY_HASH: corrupted project binding')
        if document['project_id'] != project_id:
            raise ValueError('CONTINUITY_REFERENCE: bindings document disagrees with indexed project')
        self._validate_pins(document, allow_deprecated=True, verified=verified)
        verify_references(self.asset_root, document)
        return dict(document=document, sha256=row[1])

    def migrate_selected(self, project_id, instance_ids, target_revision_id, *, expected_sha256):
        """Atomically migrate only selected sidecar pins, never native v1 scenes.

        Native scene/rig compatibility admission belongs to tested adapters in
        later integration tasks. Here the only permitted change is an exact
        approved version of the same logical identity, no entity/shot rebinding.
        """
        _sha(expected_sha256)
        if (not isinstance(instance_ids, list) or not instance_ids or len(instance_ids) > 4096
                or any(not isinstance(x, str) for x in instance_ids) or len(set(instance_ids)) != len(instance_ids)):
            raise ValueError('CONTINUITY_SELECTION: unique nonempty bounded instance selection required')
        target = self.revision(target_revision_id)
        if target['deprecated']:
            raise ValueError('CONTINUITY_DEPRECATED: cannot migrate to deprecated revision')
        with self._transaction():
            target = self.revision(target_revision_id)
            if target['deprecated']:
                raise ValueError('CONTINUITY_DEPRECATED: revision deprecated during migration')
            verified = {target_revision_id: target}
            before = self._bindings(project_id, verified=verified)
            if before['sha256'] != expected_sha256:
                raise ValueError('CONTINUITY_CONFLICT: stale selected-version migration')
            bindings = deepcopy(before['document'])
            by_id = {x['instance_id']: x for x in bindings['instances']}
            if not set(instance_ids) <= set(by_id):
                raise ValueError('CONTINUITY_SELECTION: unknown selected instance')
            doc = target['document']
            for name in instance_ids:
                if by_id[name]['revision']['identity_id'] != doc['identity_id']:
                    raise ValueError('CONTINUITY_IDENTITY: migration cannot change logical identity')
                old = verified[by_id[name]['revision']['revision_id']]['document']
                # Until geometry/rig adapter acceptance is implemented, migration
                # may only rebind a metadata revision of exactly the same native
                # structural payload. Changed assets require real compatibility
                # inspection, never a name/ID-only substitution.
                structural = ('asset', 'dependencies', 'geometry', 'components', 'materials', 'textures', 'rig', 'skin_weights',
                              'morphs', 'attachments', 'coordinates', 'rest_pose', 'bounds')
                if any(old[key] != doc[key] for key in structural):
                    raise ValueError('CONTINUITY_ADAPTER_REQUIRED: changed native structure needs verified compatibility adapter')
                by_id[name]['revision'] = dict(identity_id=doc['identity_id'], revision_id=doc['revision_id'],
                    semantic_version=doc['semantic_version'], sha256=target['sha256'])
            bindings = validate_document(bindings, 'bindings')
            self._validate_pins(bindings, allow_deprecated=True, verified=verified)
            checksum = digest(bindings)
            self.db.execute('UPDATE projects SET document=?,hash=? WHERE id=?', (canonical_bytes(bindings), checksum, project_id))
            self._history('migrate-selected', project_id, dict(before_sha256=expected_sha256, after_sha256=checksum,
                instance_ids=sorted(instance_ids), target_revision_id=target_revision_id))
        return checksum

    def history(self):
        return [dict(sequence=row[0], action=row[1], subject=row[2], details=_unpack(row[3]))
                for row in self.db.execute('SELECT sequence,action,subject,details FROM history ORDER BY sequence')]

    def history_page(self, *, limit=100, cursor=None):
        """Read a bounded history page from a stable sequence high-water mark.

        The opaque cursor carries the last returned sequence and the high-water
        mark captured on the first call. Later inserts therefore appear only in
        a newly started query, even when another registry handle writes between
        pages. The query itself reads at most ``limit + 1`` rows and unpacks only
        the rows returned to the caller.
        """
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError('CONTINUITY_LIMIT: history page limit must be between 1 and 1000')

        after = 0
        if cursor is None:
            high_water_mark = self.db.execute(
                'SELECT coalesce(max(sequence), 0) FROM history').fetchone()[0]
        else:
            if not isinstance(cursor, str) or not cursor or len(cursor) > 256:
                raise ValueError('CONTINUITY_CURSOR: invalid history cursor')
            try:
                raw = base64.urlsafe_b64decode(cursor.encode('ascii') + b'=' * (-len(cursor) % 4))
                state = json.loads(raw.decode('ascii'))
                if (not isinstance(state, dict) or set(state) != {'after', 'high_water_mark'}
                        or type(state['after']) is not int or type(state['high_water_mark']) is not int
                        or state['after'] < 0 or state['high_water_mark'] < state['after']):
                    raise ValueError
                after, high_water_mark = state['after'], state['high_water_mark']
            except (ValueError, TypeError, UnicodeError, json.JSONDecodeError):
                raise ValueError('CONTINUITY_CURSOR: invalid history cursor') from None

        rows = self.db.execute(
            'SELECT sequence,action,subject,details FROM history '
            'WHERE sequence > ? AND sequence <= ? ORDER BY sequence LIMIT ?',
            (after, high_water_mark, limit + 1)).fetchall()
        has_more = len(rows) > limit
        selected = rows[:limit]
        items = [dict(sequence=row[0], action=row[1], subject=row[2], details=_unpack(row[3]))
                 for row in selected]
        next_cursor = None
        if has_more and selected:
            state = json.dumps({'after': selected[-1][0], 'high_water_mark': high_water_mark},
                               separators=(',', ':'), sort_keys=True).encode('ascii')
            next_cursor = base64.urlsafe_b64encode(state).decode('ascii').rstrip('=')
        return dict(items=items, next_cursor=next_cursor, high_water_mark=high_water_mark,
                    has_more=has_more)
