"""Create symlink fixtures; skip only where Windows withholds the privilege.

An unprivileged Windows account cannot create symbolic links (WinError 1314), so
the test cannot be set up there. Every other failure, and every failure on
Linux or macOS, is still raised. The strict public delivery gate also reports
these skips as failures, so its Windows runner must hold the privilege.
"""
import os

WINDOWS = os.name == 'nt'
PRIVILEGE_NOT_HELD = 1314
SKIP_REASON = 'Windows symlink creation privilege is unavailable (WinError 1314)'


def symlink_or_skip(test, link, target, *, target_is_directory=False):
    """Create link -> target, or skip the test (or its current subTest)."""
    try:
        link.symlink_to(target, target_is_directory=target_is_directory)
    except OSError as error:
        if WINDOWS and getattr(error, 'winerror', None) == PRIVILEGE_NOT_HELD:
            test.skipTest(SKIP_REASON)
        raise


def require_symlinks(test, directory):
    """Check up front, for links that are created later inside the code under test."""
    probe = directory / 'symlink-capability-probe'
    symlink_or_skip(test, probe, directory / 'symlink-capability-target', target_is_directory=True)
    probe.unlink()
