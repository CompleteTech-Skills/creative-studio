"""Run the LookDev contract suite on two workers, keeping module fixtures together."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import io
import multiprocessing
import sys
import unittest


# Approximate local seconds. Stale weights change only the order of work.
SECONDS = {
    'test_rig_lookdev_proc_textures': 139,
    'test_rig_lookdev_hdri_gen': 81,
    'test_rig_lookdev_pack': 23,
    'test_rig_lookdev_materialx': 21,
    'test_rig_lookdev_gaffer': 14,
    'test_rig_lookdev_cube_lut': 10,
}


def cost(test):
    if isinstance(test, unittest.TestSuite):
        return max(map(cost, test), default=0)
    return SECONDS.get(type(test).__module__, 0)


def run_module(suite):
    log = io.StringIO()
    result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    return result.wasSuccessful(), log.getvalue()


def main():
    suite = unittest.TestLoader().discover('tests', pattern='*lookdev*py')
    if not suite.countTestCases():
        sys.exit('No LookDev tests discovered')
    passed = True
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs = [pool.submit(run_module, module) for module in sorted(suite, key=cost, reverse=True)]
        for job in as_completed(jobs):
            ok, log = job.result()
            sys.stderr.write(log)
            passed = passed and ok
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
