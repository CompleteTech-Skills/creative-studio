"""Read-only planner for explicitly declared Studio project outputs."""
from pathlib import Path
import stat
import unicodedata

from studio_project_contracts import validate_project


_PROTECTED_NAMES = frozenset({
    'studio-project.json', 'project.json', 'provenance.json',
    'metadata.json', 'review.json', 'reviews.json', 'receipt.json',
    'receipts.json', 'review-records.json', 'review_records.json',
})
_PROTECTED_DIRS = frozenset({
    'provenance', 'review', 'reviews', 'receipts', 'review-records',
    'review_records', 'metadata',
})


def _portable_key(value):
    return unicodedata.normalize('NFD', unicodedata.normalize('NFD', value).casefold())


def _protected(path, input_keys):
    if _portable_key(path) in input_keys:
        return 'declared project input'
    parts = path.casefold().split('/')
    if any(part in _PROTECTED_DIRS or any(
            marker in part for marker in ('provenance', 'review', 'metadata'))
           for part in parts[:-1]):
        return 'project provenance, metadata, or review record'
    name = parts[-1]
    if name in _PROTECTED_NAMES or name.startswith('studio-project.') or name == 'project' or any(
            marker in name for marker in ('provenance', 'review', 'metadata')):
        return 'project metadata, provenance, or review record'
    return None


def _inspect(root, relative):
    """Return (reason, stat) without following any path component symlink."""
    current = root
    parts = relative.split('/')
    for index, part in enumerate(parts):
        current = current / part
        try:
            info = current.lstat()
        except FileNotFoundError:
            return 'missing declared output', None
        except OSError as exc:
            return 'cannot inspect declared output: ' + exc.strerror, None
        if stat.S_ISLNK(info.st_mode):
            return 'symlink traversal is not eligible', None
        if index != len(parts) - 1 and not stat.S_ISDIR(info.st_mode):
            return 'parent path is not a directory', None
    if not stat.S_ISREG(info.st_mode):
        return 'declared output is not a regular file', None
    if info.st_nlink != 1:
        return 'hard link makes source ownership ambiguous', None
    return None, info


def plan_clean(project, root):
    """Plan eligible regular files from target outputs; never alter the tree.

    A declared output is the positive evidence of build ownership. Inputs and
    conventional metadata, provenance and review records remain protected.
    Missing or unsafe candidates are returned as explicit exclusions.
    """
    validate_project(project)
    root = Path(root)
    try:
        root_info = root.lstat()
    except OSError as exc:
        raise ValueError('STUDIO_CLEAN_ROOT: project root cannot be inspected') from exc
    if stat.S_ISLNK(root_info.st_mode) or not stat.S_ISDIR(root_info.st_mode):
        raise ValueError('STUDIO_CLEAN_ROOT: project root must be a real directory')

    input_keys = {_portable_key(path) for target in project['targets'] for path in target['inputs']}
    outputs = sorted(path for target in project['targets'] for path in target['outputs'])
    eligible = []
    excluded = []
    total = 0
    for relative in outputs:
        reason = _protected(relative, input_keys)
        if reason is None:
            reason, info = _inspect(root, relative)
        else:
            info = None
        if reason is not None:
            excluded.append({'path': relative, 'reason': reason})
        else:
            eligible.append(relative)
            total += info.st_size
    return {'files': eligible, 'bytes': total, 'excluded': excluded}
