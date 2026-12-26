#!/usr/bin/env python3
"""Measure the real peak memory of continuity admissions and print it as JSON.

A process peak never goes down, so this needs a process of its own and the order
of the steps matters. test_rig_continuity_capabilities.py starts it and checks
the report. On Linux a process that a large one starts directly begins with the
large one's peak; start this from a small process, such as a shell.
"""
import json

from test_rig_continuity_capabilities import CapabilityTest, RigOwner


class MeasuredCase(CapabilityTest):
    def hold_measured_peak(self):
        """Keep the real measurement."""


def admit(case, *pairs, waste_bytes=0):
    """Run one admission of (owner, request) pairs. The last owner can waste memory while it works."""
    checks = [check for _, request in pairs for check in request['checks']]
    for number, check in enumerate(checks):
        check['id'] = f'check-{number}'
    owner = pairs[-1][0]
    execute, calls = owner.execute, []

    def work(check):
        calls.append(len(b'x' * waste_bytes))  # Written, not only reserved, so every page is resident.
        return execute(check)

    owner.execute = work
    result = case.engine(*[owner for owner, _ in pairs]).run(dict(pairs[0][1], checks=checks))
    return [dict(capability=row['capability'], outcome=row['outcome'], error=row['error'],
                 gates=row['unsatisfied_gates'], executed=bool(calls),
                 peak=((row['measurements'] or {}).get('admission_resources') or {}).get('process_peak_rss_bytes'))
            for row in result['checks']]


def main():
    case = MeasuredCase()
    case.setUp()
    try:
        native = admit(case, *[case.bound(name) for name in RigOwner.SUPPORTED], case.image_owner_and_request())
        rig, image = case.bound('geometry-inspection'), case.image_owner_and_request()
        changed = dict(rig[1], project_revision=dict(case.project, sha256='0'*64))
        repeated = []
        for _ in range(20):
            for owner, request in ((rig[0], changed), rig, image):
                result = case.engine(owner).run(request)
                row = result['checks'][0]
                repeated.append(dict(outcome=result['outcome'], gates=row['unsatisfied_gates'],
                                     peak=((row['measurements'] or {}).get('admission_resources') or {}).get('process_peak_rss_bytes')))
        during, = admit(case, case.image_owner_and_request(), waste_bytes=256*1024*1024)
        # The memory is free again, but the peak stays.
        after, = admit(case, case.bound('geometry-inspection'))
    finally:
        case.tearDown()
    ordinary = CapabilityTest('test_actual_rig_geometry_probe_and_source_preservation').run()
    print(json.dumps(dict(native=native, repeated=repeated, waste_during_work=during, work_after_waste=after,
                          other_tests_unaffected=ordinary.wasSuccessful())))


if __name__ == '__main__':
    main()
