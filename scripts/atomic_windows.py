"""Windows namespace-pinned private directory publication using OS handles.

The adapters pin every ancestor before caller I/O, deny delete sharing for the
entire context, reject reparse points, and rename the held payload by handle.
No pathname stat-then-rename is used as proof of source identity. This does not
isolate callers from hostile processes running as the same Windows user.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import ctypes
import errno
from functools import lru_cache
import os
from pathlib import Path, PureWindowsPath
import re
import secrets


_READ_ATTRIBUTES = 0x80
_TRAVERSE = 0x20
_DELETE = 0x10000
_DIRECTORY = 0x10
_REPARSE = 0x400
_INVALID = ctypes.c_void_p(-1).value
_DWORD = ctypes.c_uint32
_HANDLE = ctypes.c_void_p
_PINS = ContextVar('atomic_windows_directory_pins', default=())


class _Attributes(ctypes.Structure):
    _fields_ = [('attributes', _DWORD), ('reparse_tag', _DWORD)]


class _FileIdInfo(ctypes.Structure):
    _fields_ = [('volume_serial', ctypes.c_uint64), ('file_id', ctypes.c_ubyte * 16)]


class _RenameInfo(ctypes.Structure):
    _fields_ = [('replace', ctypes.c_ubyte), ('root', _HANDLE),
                ('name_bytes', _DWORD), ('name', ctypes.c_wchar * 1)]


class _SecurityAttributes(ctypes.Structure):
    _fields_ = [('length', _DWORD), ('descriptor', ctypes.c_void_p),
                ('inherit_handle', ctypes.c_int)]


class _Acl(ctypes.Structure):
    _fields_ = [('revision', ctypes.c_ubyte), ('reserved', ctypes.c_ubyte),
                ('size', ctypes.c_uint16), ('count', ctypes.c_uint16),
                ('reserved2', ctypes.c_uint16)]


class _AllowedAce(ctypes.Structure):
    _fields_ = [('kind', ctypes.c_ubyte), ('flags', ctypes.c_ubyte),
                ('size', ctypes.c_uint16), ('mask', _DWORD)]


def supported():
    return os.name == 'nt' and callable(getattr(ctypes, 'WinDLL', None))


@lru_cache(maxsize=1)
def _api():
    if not supported():
        raise OSError(errno.ENOTSUP, 'Windows handle-pinned publication is unavailable')
    api = ctypes.WinDLL('kernel32', use_last_error=True)
    api.CreateFileW.argtypes = [ctypes.c_wchar_p, _DWORD, _DWORD,
                               ctypes.c_void_p, _DWORD, _DWORD, _HANDLE]
    api.CreateFileW.restype = _HANDLE
    api.CloseHandle.argtypes = [_HANDLE]
    api.CloseHandle.restype = ctypes.c_int
    api.GetFileInformationByHandleEx.argtypes = [_HANDLE, ctypes.c_int,
                                                ctypes.c_void_p, _DWORD]
    api.GetFileInformationByHandleEx.restype = ctypes.c_int
    api.SetFileInformationByHandle.argtypes = [_HANDLE, ctypes.c_int,
                                              ctypes.c_void_p, _DWORD]
    api.SetFileInformationByHandle.restype = ctypes.c_int
    api.CreateDirectoryW.argtypes = [ctypes.c_wchar_p, ctypes.POINTER(_SecurityAttributes)]
    api.CreateDirectoryW.restype = ctypes.c_int
    api.LocalFree.argtypes = [ctypes.c_void_p]
    api.LocalFree.restype = ctypes.c_void_p
    api.GetCurrentProcess.argtypes = []
    api.GetCurrentProcess.restype = _HANDLE
    security = ctypes.WinDLL('advapi32', use_last_error=True)
    security.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = [
        ctypes.c_wchar_p, _DWORD, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    security.ConvertStringSecurityDescriptorToSecurityDescriptorW.restype = ctypes.c_int
    security.OpenProcessToken.argtypes = [_HANDLE, _DWORD, ctypes.POINTER(_HANDLE)]
    security.OpenProcessToken.restype = ctypes.c_int
    security.GetTokenInformation.argtypes = [_HANDLE, ctypes.c_int, ctypes.c_void_p,
                                             _DWORD, ctypes.POINTER(_DWORD)]
    security.GetTokenInformation.restype = ctypes.c_int
    security.ConvertSidToStringSidW.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    security.ConvertSidToStringSidW.restype = ctypes.c_int
    security.GetSecurityInfo.argtypes = [_HANDLE, ctypes.c_int, _DWORD,
                                        ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
                                        ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
                                        ctypes.POINTER(ctypes.c_void_p)]
    security.GetSecurityInfo.restype = _DWORD
    security.GetSecurityDescriptorControl.argtypes = [ctypes.c_void_p,
                                                      ctypes.POINTER(ctypes.c_uint16),
                                                      ctypes.POINTER(_DWORD)]
    security.GetSecurityDescriptorControl.restype = ctypes.c_int
    security.GetAce.argtypes = [ctypes.c_void_p, _DWORD, ctypes.POINTER(ctypes.c_void_p)]
    security.GetAce.restype = ctypes.c_int
    api._security = security
    return api


def _error(path):
    error = ctypes.get_last_error()
    if error in (80, 183):
        return FileExistsError(errno.EEXIST, 'exclusive publication target exists', str(path))
    return ctypes.WinError(error)


def _close(handle):
    if not _api().CloseHandle(handle):
        raise _error('directory handle')


def _finish_cleanups(primary, operations):
    """Run each owned cleanup, keeping the first error as the primary one."""
    first = primary
    for operation in operations:
        try:
            operation()
        except BaseException as error:
            if first is None:
                first = error
            elif hasattr(first, 'add_note'):
                first.add_note('Windows cleanup also failed: ' + str(error))
    if primary is None and first is not None:
        raise first


def _attributes(handle):
    result = _Attributes()
    if not _api().GetFileInformationByHandleEx(handle, 9, ctypes.byref(result),
                                              ctypes.sizeof(result)):
        raise _error('directory handle attributes')
    return result.attributes


def _open(path, *, delete=False, traverse=True, inspect_security=False):
    # FILE_SHARE_READ|FILE_SHARE_WRITE deliberately omits FILE_SHARE_DELETE.
    # OPEN_REPARSE_POINT inspects the link itself rather than following it.
    access = (_READ_ATTRIBUTES | (_TRAVERSE if traverse else 0)
              | (_DELETE if delete else 0) | (0x20000 if inspect_security else 0))
    handle = _api().CreateFileW(str(path), access,
                               3, None, 3, 0x02000000 | 0x00200000, None)
    if handle == _INVALID:
        raise _error(path)
    return handle


def _sid_string(sid):
    if not sid:
        raise ValueError('private stage security descriptor has no owner or trustee')
    result = ctypes.c_void_p()
    api = _api()
    if not api._security.ConvertSidToStringSidW(sid, ctypes.byref(result)):
        raise _error('security identifier')
    try:
        return ctypes.wstring_at(result)
    finally:
        api.LocalFree(result)


@lru_cache(maxsize=1)
def _current_user_sid():
    api = _api(); token = _HANDLE()
    if not api._security.OpenProcessToken(api.GetCurrentProcess(), 8, ctypes.byref(token)):
        raise _error('process token')
    try:
        required = _DWORD()
        api._security.GetTokenInformation(token, 1, None, 0, ctypes.byref(required))
        if not ctypes.sizeof(ctypes.c_void_p) <= required.value <= 65536:
            raise ValueError('process token user exceeds bounded security metadata')
        buffer = ctypes.create_string_buffer(required.value)
        if not api._security.GetTokenInformation(token, 1, buffer, len(buffer), ctypes.byref(required)):
            raise _error('process token user')
        # TOKEN_USER begins with SID_AND_ATTRIBUTES, whose first member is PSID.
        return _sid_string(ctypes.c_void_p.from_buffer(buffer).value)
    finally:
        _close(token)


def _validate_private_wrapper(handle):
    """Validate ownership and exact protected ACL through the held object."""
    api = _api(); owner = ctypes.c_void_p(); dacl = ctypes.c_void_p()
    descriptor = ctypes.c_void_p()
    error = api._security.GetSecurityInfo(handle, 1, 5, ctypes.byref(owner), None,
                                          ctypes.byref(dacl), None, ctypes.byref(descriptor))
    if error:
        raise ctypes.WinError(error)
    try:
        user = _current_user_sid()
        if _sid_string(owner) != user or not dacl:
            raise ValueError('private stage owner or DACL changed before acquisition')
        control = ctypes.c_uint16(); revision = _DWORD()
        if not api._security.GetSecurityDescriptorControl(descriptor, ctypes.byref(control), ctypes.byref(revision)):
            raise _error('private stage DACL control')
        if not control.value & 0x1000 or _Acl.from_address(dacl.value).count != 2:
            raise ValueError('private stage DACL must remain protected and owner/System only')
        trustees = set()
        for index in range(2):
            pointer = ctypes.c_void_p()
            if not api._security.GetAce(dacl, index, ctypes.byref(pointer)):
                raise _error('private stage access rule')
            rule = _AllowedAce.from_address(pointer.value)
            if rule.kind != 0 or rule.flags != 3 or rule.size < 16 or rule.mask != 0x1f01ff:
                raise ValueError('private stage access rule changed before acquisition')
            trustees.add(_sid_string(pointer.value + ctypes.sizeof(_AllowedAce)))
        if trustees != {user, 'S-1-5-18'}:
            raise ValueError('private stage grants access outside its owner and LocalSystem')
    finally:
        api.LocalFree(descriptor)


def _mkdir_private(path):
    # Protected DACL: only this process user and LocalSystem, inherited by
    # files and subdirectories. A Python mkdir(mode=0700) alone is not private
    # on Windows, where the numeric mode does not establish this ACL.
    descriptor = ctypes.c_void_p()
    api = _api()
    user = _current_user_sid()
    if not api._security.ConvertStringSecurityDescriptorToSecurityDescriptorW(
            f'O:{user}D:P(A;OICI;FA;;;{user})(A;OICI;FA;;;SY)', 1,
            ctypes.byref(descriptor), None):
        raise _error(path)
    try:
        attributes = _SecurityAttributes(ctypes.sizeof(_SecurityAttributes), descriptor, 0)
        if not api.CreateDirectoryW(str(path), ctypes.byref(attributes)):
            raise _error(path)
    finally:
        api.LocalFree(descriptor)


def _component(name):
    if (not isinstance(name, str) or not name or name in ('.', '..')
            or any(character in name for character in '/\\:<>"|?*')
            or name[-1] in (' ', '.') or any(ord(character) < 32 for character in name)
            or re.match(r'(?i)^(CON|CONIN\$|CONOUT\$|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])(?:\.|$)', name)):
        raise ValueError('Windows publication names must be ordinary single filename components')
    return name


def _path(path):
    raw = os.fspath(path)
    if not isinstance(raw, str) or '\0' in raw:
        raise ValueError('Windows publication paths must be strings')
    original = PureWindowsPath(raw)
    if '..' in original.parts or original.drive and not original.root:
        raise ValueError('Windows publication paths cannot traverse parents or use drive-relative paths')
    result = Path(raw).absolute()
    parsed = PureWindowsPath(str(result))
    if not re.fullmatch(r'[A-Za-z]:', parsed.drive) or parsed.root != '\\':
        raise ValueError('Windows handle publication requires an ordinary local drive path')
    for part in parsed.parts[1:]:
        _component(part)
    return result


def validate_destination(destination):
    """Admit the spelling of an ordinary local publication destination."""
    destination = _path(destination)
    _component(destination.name)
    return destination


class _DirectoryPin:
    def __init__(self, path, handle, stage=None):
        self.path = path
        self._handle = handle
        self._active = True
        self._stage = stage

    def identity(self):
        """Return the pinned directory's native volume serial and file ID."""
        if not self._active:
            raise ValueError('directory pin is inactive')
        info = _FileIdInfo()
        if not _api().GetFileInformationByHandleEx(self._handle, 18, ctypes.byref(info), ctypes.sizeof(info)):
            raise _error(self.path)
        return info.volume_serial, bytes(info.file_id)

    @contextmanager
    def pin_child(self, name, *, create=False):
        """Pin a physical direct child without reopening the held ancestors."""
        if not self._active or self._stage is not None and self._stage.published:
            raise ValueError('directory pin is inactive or has already been published')
        _component(name)
        if type(create) is not bool:
            raise ValueError('child creation policy must be a boolean')
        child = self.path / name
        if create:
            child.mkdir(mode=0o700)
        with pinned_directory(child) as pin:
            yield pin


@contextmanager
def pinned_directory(path):
    """Lend a stable ordinary Path while all its directory ancestors are pinned."""
    _api()  # Unsupported hosts fail before inspecting or touching caller paths.
    path = _path(path)
    handles = []
    registration = None
    result = None
    owner = None
    counted = False
    body_error = None
    try:
        parent = None
        suffix = None
        for candidate in sorted(_PINS.get(), key=lambda pin: len(pin.path.parts), reverse=True):
            if not candidate._active or candidate._stage is not None and candidate._stage.published:
                continue
            try:
                relative = path.relative_to(candidate.path)
            except ValueError:
                continue
            parent = candidate
            suffix = relative.parts
            break
        if parent is not None:
            current = parent.path
            handle = parent._handle
            owner = parent._stage
            attributes = _attributes(handle)
            if not attributes & _DIRECTORY or attributes & _REPARSE:
                raise ValueError('registered Windows directory is no longer valid')
            parts = suffix
        else:
            current = Path(path.anchor)
            parts = (None, *path.parts[1:])
        for part in parts:
            if part is not None:
                current /= part
            handle = _open(current)
            handles.append(handle)
            attributes = _attributes(handle)
            if not attributes & _DIRECTORY or attributes & _REPARSE:
                raise ValueError('Windows publication ancestors must be physical directories without reparse points')
        result = _DirectoryPin(path, handle, owner)
        if owner is not None and handles:
            owner._children += 1
            counted = True
        registration = _PINS.set((*_PINS.get(), result))
        yield result
    except BaseException as exc:
        body_error = exc
        raise
    finally:
        if registration is not None:
            _PINS.reset(registration)
        if result is not None:
            result._active = False
        if counted:
            owner._children -= 1
        _finish_cleanups(body_error, [lambda handle=handle: _close(handle)
                                      for handle in reversed(handles)])


def _rename_handle(handle, destination):
    # All destination ancestors are already held without delete sharing. The
    # fully qualified spelling is therefore stable for this operation. Use the
    # documented NULL-RootDirectory form: the Win32 adapter on supported runners
    # rejects a non-NULL relative root with ERROR_INVALID_PARAMETER.
    encoded = str(destination).encode('utf-16-le')
    offset = _RenameInfo.name.offset
    size = max(ctypes.sizeof(_RenameInfo), offset + len(encoded) + 2)
    buffer = ctypes.create_string_buffer(size)
    header = _RenameInfo.from_buffer(buffer)
    header.replace = 0
    header.root = None
    header.name_bytes = len(encoded)
    ctypes.memmove(ctypes.addressof(buffer) + offset, encoded, len(encoded))
    if not _api().SetFileInformationByHandle(handle, 3, buffer, size):
        error = _error(destination)
        if __package__:
            from .atomic_publish import _windows_rename_error
        else:
            from atomic_publish import _windows_rename_error
        raise _windows_rename_error(error, destination)


def _delete_handle(handle):
    delete = ctypes.c_ubyte(1)
    if not _api().SetFileInformationByHandle(handle, 4, ctypes.byref(delete), 1):
        raise _error('owned private entry')


def _clear_owned(path, *, max_depth, max_entries, depth=0, count=None):
    if count is None:
        count = [0]
    if depth > max_depth:
        raise ValueError('private stage cleanup exceeds directory depth budget')
    # Every directory being scanned is already held with delete sharing denied.
    with os.scandir(path) as entries:
        for entry in entries:
            count[0] += 1
            if count[0] > max_entries:
                raise ValueError('private stage cleanup exceeds entry budget')
            handle = _open(entry.path, delete=True, traverse=False)
            body_error = None
            try:
                attributes = _attributes(handle)
                if attributes & _DIRECTORY and not attributes & _REPARSE:
                    _clear_owned(Path(entry.path), max_depth=max_depth, max_entries=max_entries,
                                 depth=depth + 1, count=count)
                # Delete the exact held object, including a reparse point itself.
                _delete_handle(handle)
            except BaseException as exc:
                body_error = exc
                raise
            finally:
                _finish_cleanups(body_error, [lambda: _close(handle)])


class PrivateStage(_DirectoryPin):
    """A pinned Path for writers plus exclusive publication of the exact payload."""
    def __init__(self, path, handle):
        super().__init__(path, handle)
        self._stage = self
        self._children = 0
        self.published = False

    def publish_to(self, destination):
        """Rename the held payload by handle; never replace a destination."""
        if not self._active or self.published:
            raise ValueError('private stage is inactive or has already been published')
        if self._children:
            raise ValueError('close child directory pin contexts before publication')
        destination = validate_destination(destination)
        with pinned_directory(destination.parent) as parent:
            _rename_handle(self._handle, parent.path / destination.name)
            self.published = True


@contextmanager
def private_stage(parent, *, prefix='.publish-', cleanup=True, cleanup_on_error=True,
                  cleanup_max_depth=64, cleanup_max_entries=100000):
    """Yield a Windows Path stage pinned before all caller writes and checks.

    Call ``stage.publish_to(destination)`` after verifying the complete payload.
    Writers must finish before publication or exit. The empty private wrapper is
    retained; cleanup never removes its public basename. Native sharing modes
    keep ancestors and payload names stable until their handles close.
    Consumers with a known closure may size cleanup to its directory depth and
    total entry count.
    """
    _api()
    if not isinstance(prefix, str) or not re.fullmatch(r'[A-Za-z0-9._-]{1,64}', prefix):
        raise ValueError('private stage prefix must be one bounded portable component')
    if type(cleanup) is not bool or type(cleanup_on_error) is not bool:
        raise ValueError('private stage cleanup policies must be booleans')
    if type(cleanup_max_depth) is not int or cleanup_max_depth < 0:
        raise ValueError('private stage cleanup requires a nonnegative depth limit')
    if type(cleanup_max_entries) is not int or cleanup_max_entries < 0:
        raise ValueError('private stage cleanup requires a nonnegative entry limit')
    with pinned_directory(parent) as parent_pin:
        for _ in range(64):
            wrapper = parent_pin.path / (prefix + secrets.token_hex(16))
            try:
                _mkdir_private(wrapper)
                break
            except FileExistsError:
                continue
        else:
            raise FileExistsError(errno.EEXIST, 'private stage name collision budget exhausted')
        wrapper_handle = _open(wrapper, inspect_security=True)
        payload_handle = None
        stage = None
        body_error = None
        outer_error = None
        try:
            attributes = _attributes(wrapper_handle)
            if not attributes & _DIRECTORY or attributes & _REPARSE:
                raise ValueError('private wrapper changed before acquisition')
            _validate_private_wrapper(wrapper_handle)
            payload = wrapper / 'payload'
            payload.mkdir(mode=0o700)
            payload_handle = _open(payload, delete=True)
            attributes = _attributes(payload_handle)
            if not attributes & _DIRECTORY or attributes & _REPARSE:
                raise ValueError('private payload changed before acquisition')
            stage = PrivateStage(payload, payload_handle)
            registration = _PINS.set((*_PINS.get(), stage))
            try:
                yield stage
            except BaseException as exc:
                body_error = exc
                raise
            finally:
                _PINS.reset(registration)
                stage._active = False
                if not stage.published and cleanup and (body_error is None or cleanup_on_error):
                    try:
                        _clear_owned(payload, max_depth=cleanup_max_depth, max_entries=cleanup_max_entries)
                        _delete_handle(payload_handle)
                    except BaseException as cleanup_error:
                        if body_error is None:
                            raise
                        if hasattr(body_error, 'add_note'):
                            body_error.add_note('Windows private cleanup also failed: ' + str(cleanup_error))
        except BaseException as exc:
            outer_error = exc
            raise
        finally:
            operations = []
            if payload_handle is not None:
                operations.append(lambda: _close(payload_handle))
            operations.append(lambda: _close(wrapper_handle))
            _finish_cleanups(outer_error, operations)


class _PrivateFile:
    def __init__(self, fd):
        self.fd = fd
        self.active = True
        self.published = False

    def publish_to(self, destination):
        if not self.active or self.published:
            raise ValueError('private file is inactive or already published')
        import msvcrt
        destination = validate_destination(destination)
        with pinned_directory(destination.parent) as parent:
            _rename_handle(msvcrt.get_osfhandle(self.fd), parent.path / destination.name)
            self.published = True


@contextmanager
def private_file(parent):
    """Internal held FILE adapter for canonical verified-file publication.

    Existing protected private directory/ancestor ownership is reused. The new
    file HANDLE permits read/write/delete for its owner, denies write/delete
    sharing, and stays open from exclusive creation through by-handle rename.
    CRT descriptor ownership closes the HANDLE exactly once on every exit.
    """
    _api()
    import msvcrt
    with private_stage(parent, prefix='.file-') as stage:
        path = stage.path / 'file'
        handle = _api().CreateFileW(str(path), 0xC0010000, 1, None, 1,
                                   0x00200000, None)  # READ|WRITE|DELETE; CREATE_NEW
        if handle == _INVALID:
            raise _error(path)
        try:
            attributes = _attributes(handle)
            if attributes & (_DIRECTORY | _REPARSE):
                raise ValueError('private publication payload must be an ordinary file')
            descriptor = msvcrt.open_osfhandle(handle, os.O_RDWR | os.O_BINARY)
        except BaseException as exc:
            _finish_cleanups(exc, [lambda: _close(handle)])
            raise
        payload = _PrivateFile(descriptor)
        body_error = None
        try:
            yield payload
        except BaseException as exc:
            body_error = exc
            raise
        finally:
            payload.active = False
            _finish_cleanups(body_error, [lambda: os.close(descriptor)])
