"""Exclusive directory publication for Director performances and scene projects."""
from contextlib import ExitStack
import hashlib
import os
from pathlib import Path
import stat
import tempfile

from atomic_publish import (_copy_verified_file, pinned_directory_fd, private_stage_fd,
                            rename_no_replace_at, windows_private_stage)
from rig_errors import require


def _copy_directory(source, parent_fd, name):
    """Create and verify a private tree without reopening the public stage name."""
    os.mkdir(name, 0o700, dir_fd=parent_fd)
    directory = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
    try:
        identity = os.fstat(directory)
        names = set()
        for path in source.iterdir():
            names.add(path.name)
            info = path.lstat()
            if stat.S_ISDIR(info.st_mode):
                _copy_directory(path, directory, path.name)
                continue
            require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1,
                    'DIRECTOR_PATH', 'Expected private regular scene files.')
            with path.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
                target = os.open(path.name, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                                 0o600, dir_fd=directory)
                try:
                    _copy_verified_file(stream.fileno(), target, digest, info.st_size)
                finally:
                    os.close(target)
        require(set(os.listdir(directory)) == names, 'DIRECTOR_PATH', 'Staged scene inventory changed.')
        return identity
    finally:
        os.close(directory)


def _scratch_parent():
    # Blender, the rig writers and the library need ordinary nonsymlink paths.
    # Only use a temporary namespace protected against other users' renames.
    parent = Path(tempfile.gettempdir()).resolve()
    for directory in (*reversed(parent.parents), parent):
        info = directory.lstat()
        require(stat.S_ISDIR(info.st_mode) and info.st_uid in (0, os.geteuid())
                and (info.st_mode & stat.S_ISVTX or not info.st_mode & 0o022),
                'DIRECTOR_PATH', 'Scene assembly requires a protected temporary directory.')
    return parent


def publish_scene(destination, prefix, assemble):
    """Run the path-based writers privately and publish only the verified payload."""
    require(destination.name and '..' not in destination.parts, 'DIRECTOR_PATH',
            'Use a named destination without parent traversal.')
    admitted = destination.parent.lstat()
    published = False
    try:
        with ExitStack() as pins:
            if os.name == 'nt':
                stage = pins.enter_context(windows_private_stage(destination.parent, prefix=prefix))
                require(os.path.samestat(admitted, destination.parent.lstat()),
                        'DIRECTOR_PATH', 'Destination parent changed before pinning.')
                report = assemble(stage.path)
                stage.publish_to(destination)
            else:
                parent = pins.enter_context(pinned_directory_fd(destination.parent))
                require(os.path.samestat(admitted, os.fstat(parent)),
                        'DIRECTOR_PATH', 'Destination parent changed before pinning.')
                with tempfile.TemporaryDirectory(dir=_scratch_parent(), prefix='director-') as scratch:
                    report = assemble(Path(scratch))
                    stage = pins.enter_context(private_stage_fd(parent, prefix=prefix))
                    payload = _copy_directory(Path(scratch), stage, 'payload')
                require(os.path.samestat(admitted, destination.parent.lstat()),
                        'DIRECTOR_PATH', 'Destination parent changed before publication.')
                require(os.path.samestat(payload, os.stat('payload', dir_fd=stage, follow_symlinks=False)),
                        'DIRECTOR_PATH', 'Staged scene changed before publication.')
                rename_no_replace_at(stage, 'payload', parent, destination.name)
            published = True
    except OSError:
        if not published:
            raise
        report['publication_warning'] = 'Scene published. Temporary resources may need cleanup.'
    return report
