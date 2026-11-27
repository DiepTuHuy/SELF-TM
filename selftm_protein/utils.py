"""Tiện ích cho data pipeline bài protein: nạp checkpoint / pickle an toàn và đọc file trên HTTP Range.
   Checkpoint và pickle gốc của DRAKES nạp bằng unpickler GIỚI HẠN: chỉ danh sách lớp/hàm tối thiểu để dựng
   tensor + kiểu cơ bản (không eval/exec/__import__); lớp lạ -> đối tượng rỗng vô hại."""
import time, types, pickle
import numpy as np
import torch


class _Dummy:
    def __init__(self, *a, **k):
        self._a, self._k = a, k

    def __setstate__(self, st):
        self.__dict__["_state"] = st


_SAFE_CLS = {
    "collections": {"OrderedDict", "defaultdict", "deque", "Counter"},
    "builtins": {"dict", "list", "tuple", "set", "frozenset", "int", "float", "complex", "str", "bytes", "bytearray",
                 "bool", "slice", "range", "object", "NoneType"},
    "copyreg": {"_reconstructor"}, "_codecs": {"encode"},
    "numpy": {"dtype", "ndarray"}, "numpy.core.multiarray": {"_reconstruct", "scalar"},
    "numpy._core.multiarray": {"_reconstruct", "scalar"},
    "numpy.dtypes": {"Float32DType", "Float64DType", "Int64DType", "Int32DType", "UInt8DType", "BoolDType"},
    "torch._utils": {"_rebuild_tensor", "_rebuild_tensor_v2", "_rebuild_parameter", "_rebuild_parameter_with_state",
                     "_rebuild_device_tensor_from_numpy"},
    "torch": {"Size", "device"}}


class _SafeUnpickler(pickle.Unpickler):
    """Nạp checkpoint/pickle của tác giả mà KHÔNG cho phép thực thi mã: chỉ một danh sách lớp/hàm tối thiểu đủ để
       dựng tensor + kiểu cơ bản. Mọi thứ khác (eval, os.system, cấu hình omegaconf…) -> lớp rỗng vô hại."""

    def find_class(self, mod, name):
        if mod == "__builtin__":
            mod, name = "builtins", {"long": "int", "unicode": "str"}.get(name, name)
        ok = name in _SAFE_CLS.get(mod, ()) or (mod == "torch" and (name.endswith("Storage") or
                                                                     isinstance(getattr(torch, name, None), torch.dtype)))
        if ok:
            return super().find_class(mod, name)
        return type(name, (_Dummy,), {})


_SAFE_PICKLE = types.SimpleNamespace(Unpickler=_SafeUnpickler, load=lambda f, **k: _SafeUnpickler(f, **k).load(),
                                     __name__="safe_pickle")


def safe_load(p):
    return torch.load(p, map_location="cpu", weights_only=False, pickle_module=_SAFE_PICKLE)


def safe_pkl(p):
    with open(p, "rb") as f:
        return _SafeUnpickler(f).load()


class _HTTPFile:
    """File chỉ-đọc trên HTTP Range (đủ cho zipfile đọc mục lục). Mỗi yêu cầu đi lại link gốc (Dropbox chuyển hướng
       sang link tạm mới) và thử lại khi lỗi."""

    def __init__(s, url):
        s.url, s.pos = url, 0
        r = s._open(0, 0)
        s.size = int(r.headers["Content-Range"].split("/")[-1])
        r.close()

    def _open(s, a, b):
        import urllib.request
        err = None
        for k in range(8):
            try:
                req = urllib.request.Request(s.url, headers={"Range": f"bytes={a}-{b}", "User-Agent": "Mozilla/5.0"})
                r = urllib.request.urlopen(req, timeout=600)
                if r.status == 206:
                    return r
                r.close()
                err = RuntimeError(f"HTTP {r.status} (không hỗ trợ Range?)")
            except Exception as e:
                err = e
            time.sleep(2 + 3 * k)
        raise OSError(f"Không đọc được {s.url} [{a}-{b}]: {err}")

    def seekable(s):
        return True

    def readable(s):
        return True

    def tell(s):
        return s.pos

    def seek(s, off, wh=0):
        s.pos = off if wh == 0 else (s.pos + off if wh == 1 else s.size + off)
        return s.pos

    def read(s, n=-1):
        if n is None or n < 0:
            n = s.size - s.pos
        if n == 0 or s.pos >= s.size:
            return b""
        r = s._open(s.pos, min(s.size, s.pos + n) - 1)
        b = r.read()
        r.close()
        s.pos += len(b)
        return b
