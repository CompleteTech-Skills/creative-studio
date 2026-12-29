"""Shared standard-library-only portable path spelling policy.

Transport and native workers use this single authority; importing it does not
load image, geometry or optional runtime dependencies.
"""
from pathlib import PurePosixPath
import re
import unicodedata

_RESERVED = {'con', 'prn', 'aux', 'nul', 'conin$', 'conout$',
             *(prefix + str(index) for prefix in ('com', 'lpt') for index in range(1, 10))}
_WINDOWS_DEVICE = re.compile(r'CON|CONIN[$]|CONOUT[$]|PRN|AUX|NUL|COM[0-9¹²³]|LPT[0-9¹²³]', re.I)


def name_keys(name):
    """Keys for case and Unicode composition aliases of one component."""
    # Composition can change which side of a combining mark a folded iota lands on.
    # Folding can introduce combining marks, so compare every result in NFD.
    yield 'direct', unicodedata.normalize('NFD', name.casefold())
    for form in ('NFC', 'NFD'):
        yield form, unicodedata.normalize('NFD', unicodedata.normalize(form, name).casefold())


def _windows_stem(component):
    # Win32 ignores spaces immediately before the first extension separator.
    return component.split('.', 1)[0].rstrip(' ')


def is_windows_device_name(component):
    return _WINDOWS_DEVICE.fullmatch(_windows_stem(component)) is not None


def _scene3d_relative(name):
    # Scene3D manifests already define this spelling and its diagnostics.
    if not isinstance(name, str) or not 0 < len(name) <= 1024:
        raise ValueError('Invalid path.')
    try:
        name.encode('utf-8')
    except UnicodeError as exc:
        raise ValueError('Scene3D strings must contain UTF-8 encodable Unicode scalar values.') from exc
    if unicodedata.normalize('NFC', name) != name:
        raise ValueError('Paths must use NFC Unicode.')
    if re.search(r'[\\:\x00-\x1f<>"|?*]', name):
        raise ValueError('Path contains a nonportable character.')
    for part in name.split('/'):
        if part in ('', '.', '..') or part.startswith(' ') or part.endswith((' ', '.')):
            raise ValueError('Noncanonical path component.')
        if is_windows_device_name(part):
            raise ValueError('Windows device path is unsupported.')
    return name


def existing_relative(name, *, profile='default'):
    """Require one portable spelling; reject traversal, aliases and Windows ADS."""
    if profile == 'scene3d':
        return _scene3d_relative(name)
    if profile != 'default':
        raise ValueError('Unknown portable path profile.')
    if not isinstance(name, str) or not name or '\\' in name or ':' in name or '\x00' in name:
        raise ValueError('unsafe decomposition package path: ' + str(name))
    path = PurePosixPath(name)
    if path.is_absolute() or '..' in path.parts or path.as_posix() != name or name == '.':
        raise ValueError('unsafe decomposition package path: ' + name)
    if any(part != part.rstrip(' .') or _windows_stem(part).casefold() in _RESERVED or
           any(character in '<>"|?*' or ord(character) < 32 or ord(character) == 127 or 0xD800 <= ord(character) <= 0xDFFF for character in part)
           for part in path.parts):
        raise ValueError('unsafe or nonportable decomposition package path: ' + name)
    return name
