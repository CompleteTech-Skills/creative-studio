"""Publish an exact inventory through pinned, private directory descriptors."""
from contextlib import ExitStack, contextmanager, nullcontext
import errno
import hashlib
import os
from pathlib import PurePosixPath
import stat

import atomic_publish
from atomic_publish import pinned_directory_fd, private_stage_fd, rename_no_replace_at
from physics_worker_guard import defer_termination


def _write_file(directory, name, data):
    fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=directory)
    with os.fdopen(fd, 'wb') as stream:
        stream.write(data)


def _verify_payload(directory, expected):
    """Reject all unexpected entries, non-regular files and changed bytes."""
    allowed_dirs = {name.rsplit('/', 1)[0] for name in expected if '/' in name}
    allowed_dirs.update('/'.join(path.split('/')[:i]) for path in expected
                        for i in range(1, len(path.split('/'))))
    def walk(fd, prefix=''):
        found = set()
        for name in os.listdir(fd):
            path = prefix + name
            mode = os.stat(name, dir_fd=fd, follow_symlinks=False).st_mode
            if stat.S_ISDIR(mode) and path in allowed_dirs:
                child = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                try:
                    found.update(walk(child, path + '/'))
                finally:
                    os.close(child)
            elif stat.S_ISREG(mode) and path in expected:
                file_fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
                try:
                    info = os.fstat(file_fd)
                    if not stat.S_ISREG(info.st_mode):
                        raise ValueError('Staged entry is not a regular file')
                    hasher = hashlib.sha256()
                    size = 0
                    while True:
                        chunk = os.read(file_fd, 1024 * 1024)
                        if not chunk:
                            break
                        size += len(chunk)
                        if size > expected[path][0]:
                            raise ValueError('Staged file size changed')
                        hasher.update(chunk)
                    if (size, hasher.hexdigest()) != expected[path]:
                        raise ValueError('Staged file changed')
                finally:
                    os.close(file_fd)
                found.add(path)
            else:
                raise ValueError('Unexpected staged entry')
        return found
    if walk(directory) != set(expected):
        raise ValueError('Staged inventory changed')


class DirectoryCleanupError(OSError):
    """The directory committed, but completion or cleanup failed."""
    committed = True

    def __init__(self, receipt):
        super().__init__(errno.EIO, 'directory committed; completion or cleanup is pending')
        self.receipt = dict(receipt)


def _inventory(files):
    expected = {}
    for name, data in files.items():
        path = PurePosixPath(name)
        if (not isinstance(name, str) or not name or path.is_absolute() or
                any(part in ('', '.', '..') for part in name.split('/')) or '\\' in name or
                not isinstance(data, bytes)):
            raise ValueError('Invalid publication inventory')
        expected[name] = (len(data), hashlib.sha256(data).hexdigest())
    if not expected:
        raise ValueError('Empty publication inventory')
    return expected


def write_inventory(payload, files):
    expected = _inventory(files)
    for name, data in files.items():
        parts = name.split('/')
        current = os.dup(payload)
        try:
            for part in parts[:-1]:
                try:
                    os.mkdir(part, 0o700, dir_fd=current)
                except FileExistsError:
                    pass
                child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=current)
                os.close(current)
                current = child
            _write_file(current, parts[-1], data)
        finally:
            os.close(current)
    return expected


class _StageCleanup(ExitStack):
    def __exit__(self, *exc_info):
        # Finish clearing the pinned directory before its descriptors close.
        with defer_termination():
            return super().__exit__(*exc_info)


@contextmanager
def _publication_stage(parent, *, prefix):
    # A signal can arrive after mkdir but before the stage descriptor is owned.
    with _StageCleanup() as cleanup:
        with defer_termination():
            stage = cleanup.enter_context(private_stage_fd(parent, prefix=prefix))
        yield stage


def publish_checked_directory(destination, build_files, *, parent_fd=None, workspace=False, before_commit=None):
    """Admit, serialize and publish through one pinned parent."""
    # Without a parent descriptor we can still report a conflict, never publish.
    if not atomic_publish.private_stage_fd_supported() and os.path.lexists(destination):
        raise FileExistsError(errno.EEXIST, 'Destination already exists', destination.name)
    committed = False
    receipt = None
    try:
        parent_context = (pinned_directory_fd(destination.parent, search_only=True)
                          if parent_fd is None else nullcontext(parent_fd))
        with parent_context as parent:
            try:
                os.stat(destination.name, dir_fd=parent, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                raise FileExistsError(errno.EEXIST, 'Destination already exists', destination.name)
            if workspace:
                # Release nested outputs before writing the final payload.
                with _publication_stage(parent, prefix='.physics-demo-') as scratch:
                    files = build_files(scratch)
            else:
                files = build_files()
            with _publication_stage(parent, prefix='.physics-export-') as stage:
                os.mkdir('payload', 0o700, dir_fd=stage)
                payload = os.open('payload', os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=stage)
                try:
                    expected = write_inventory(payload, files)
                    _verify_payload(payload, expected)
                    held = os.fstat(payload)
                    named = os.stat('payload', dir_fd=stage, follow_symlinks=False)
                    if not os.path.samestat(held, named):
                        raise OSError(errno.ESTALE, 'verified publication payload name changed')
                    receipt = {'identity': (held.st_dev, held.st_ino),
                               'sha256': {name: digest for name, (_, digest) in expected.items()}}
                    if before_commit is not None:
                        before_commit()
                    rename_no_replace_at(stage, 'payload', parent, destination.name)
                    committed = True
                finally:
                    os.close(payload)

    except Exception as exc:
        if committed:
            raise DirectoryCleanupError(receipt) from exc
        raise
    return receipt
