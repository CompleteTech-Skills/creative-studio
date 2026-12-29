"""Publish a rendered VFX sprite or strip and its JSON record together."""
from contextlib import ExitStack, contextmanager, suppress
import errno
from functools import partial
import io
import os
from pathlib import Path

if os.name == 'nt':
    if __package__:
        from .atomic_windows import pinned_directory, private_stage, validate_destination
    else:
        from atomic_windows import pinned_directory, private_stage, validate_destination
else:
    if __package__:
        from .atomic_publish import pinned_directory_fd as pinned_directory, private_stage_fd, rename_no_replace_at
    else:
        from atomic_publish import pinned_directory_fd as pinned_directory, private_stage_fd, rename_no_replace_at


def _write_and_verify(files, open_file):
    for name, data in files.items():
        with open_file(name, 'xb') as stream:
            stream.write(data)
    for name, data in files.items():
        with open_file(name, 'rb') as stream:
            if stream.read(len(data) + 1) != data:
                raise OSError(errno.EIO, 'staged VFX file differs from the rendered bytes', name)


def _pin_output_ancestor(ancestor, stack):
    missing = []
    while True:
        try:
            if os.name == 'nt':
                pinned = stack.enter_context(pinned_directory(ancestor))
            else:
                # Have the OS traverse every component, including .. inside links.
                named = ancestor.stat()
            break
        except FileNotFoundError:
            # Only ordinary missing children can be created below the pin.
            if ancestor == ancestor.parent or ancestor.name == '..' or ancestor.is_symlink():
                raise
            missing.append(ancestor.name)
            ancestor = ancestor.parent

    if os.name != 'nt':
        # Resolve aliases such as macOS /var only after validating the path.
        ancestor = Path(os.path.realpath(ancestor, strict=True))
        pinned = stack.enter_context(pinned_directory(ancestor))
        if not os.path.samestat(named, os.fstat(pinned)):
            raise OSError(errno.ESTALE, 'output ancestor changed before pinning')
    return ancestor, pinned, reversed(missing)


def _open_output_parent(ancestor, parent, missing, stack):
    if os.name == 'nt':
        for name in missing:
            # The Windows pin denies moves of the parent and all its ancestors.
            with suppress(FileExistsError):
                (parent.path / name).mkdir()
            parent = stack.enter_context(parent.pin_child(name))
        return parent

    if not os.path.samestat(ancestor.stat(follow_symlinks=False), os.fstat(parent)):
        raise OSError(errno.ESTALE, 'output parent changed before publication')
    for name in missing:
        with suppress(FileExistsError):
            os.mkdir(name, dir_fd=parent)
        parent = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
        stack.callback(os.close, parent)
    return parent


def _publish(destination, parent, files):
    if os.name == 'nt':
        with private_stage(parent.path, prefix='.vfx2d-') as stage:
            _write_and_verify(files, lambda name, mode: (stage.path / name).open(mode))
            stage.publish_to(destination)
        return

    with private_stage_fd(parent, prefix='.vfx2d-') as stage_fd:
        os.mkdir('payload', dir_fd=stage_fd)
        payload_fd = os.open('payload', os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=stage_fd)
        try:
            def open_at(name, flags):
                return os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o666, dir_fd=payload_fd)

            _write_and_verify(files, partial(io.open, opener=open_at))
            named = os.stat('payload', dir_fd=stage_fd, follow_symlinks=False)
            if not os.path.samestat(os.fstat(payload_fd), named):
                raise OSError(errno.ESTALE, 'staged VFX directory changed before publication')
            rename_no_replace_at(stage_fd, 'payload', parent, destination.name)
        finally:
            os.close(payload_fd)


@contextmanager
def output_files(destination):
    """Pin before rendering, then publish the supplied pair of files on successful exit."""
    destination = Path(destination)
    if '\0' in os.fspath(destination):
        raise ValueError('output path must not contain a NUL character')
    if os.name == 'nt':
        destination = validate_destination(destination)
    elif destination.name in ('', '..') or '\\' in destination.name:
        raise ValueError('output must name a new folder using a single filename component')
    if destination.exists() or destination.is_symlink():
        raise ValueError(f'output already exists: {destination.name}; choose a new folder')
    with ExitStack() as stack:
        ancestor, pinned, missing = _pin_output_ancestor(destination.parent, stack)
        files = {}
        yield files
        if files.keys() not in ({'sprite.png', 'squash.json'}, {'strip.png', 'strip.json'}):
            raise ValueError('expected a VFX image and its record')
        parent = _open_output_parent(ancestor, pinned, missing, stack)
        _publish(destination, parent, files)
