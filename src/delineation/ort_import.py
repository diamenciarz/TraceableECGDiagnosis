"""The one place ``onnxruntime`` is imported (STA-434).

OpenECG's int8 ONNX model gives different outputs under CPU load on a host
whose CPU has AMX. ORT's MLAS asks Linux for AMX tile permission with
``arch_prctl(ARCH_REQ_XCOMP_PERM, XTILEDATA)`` while ``onnxruntime`` imports,
and then runs ``MatMulInteger`` on AMX tiles. On the affected guests the tile
registers do not survive a context switch, so a preempted GEMM returns wrong
numbers. Refusing the permission keeps MLAS on its AVX-512-VNNI or AVX2 kernel.
Integer GEMM is exact, so the outputs of a clean run do not change.

``install_guard`` loads a seccomp filter that answers that one request with
``EPERM`` and allows every other call. It must run before ``onnxruntime`` is
imported, so every import goes through ``import_onnxruntime``.
``check_amx_refused`` is the fail-closed half: it reads the kernel's own state,
never a Python flag, so a failed or late install is still caught.

Side effects: the filter sets ``no_new_privs`` and is inherited by child
processes. Windows, macOS and non-x86-64 hosts skip all of it. ``ctypes`` is
only used inside functions that run on Linux x86-64.
"""

from __future__ import annotations

import errno
import platform
import struct
import sys
import threading
from typing import Any

ARCH_GET_XCOMP_PERM = 0x1022
ARCH_REQ_XCOMP_PERM = 0x1023
XFEATURE_XTILEDATA = 18
_XTILEDATA_MASK = 1 << XFEATURE_XTILEDATA

_NR_ARCH_PRCTL = 158
_NR_SECCOMP = 317
_AUDIT_ARCH_X86_64 = 0xC000003E
_PR_SET_NO_NEW_PRIVS = 38
_PR_SET_SECCOMP = 22
_SECCOMP_MODE_FILTER = 2
_SECCOMP_SET_MODE_FILTER = 1
_SECCOMP_FILTER_FLAG_TSYNC = 1
_SECCOMP_RET_ALLOW = 0x7FFF0000
_SECCOMP_RET_ERRNO = 0x00050000

# Classic BPF over struct seccomp_data: nr at 0, arch at 4, args[0] at 16.
_LD_ABS = 0x20
_JEQ_K = 0x15
_RET_K = 0x06
_OFF_NR, _OFF_ARCH, _OFF_ARG0 = 0, 4, 16

_LOCK = threading.Lock()
_INSTALLED = False


def amx_guard_applies() -> bool:
    """Only Linux on x86-64 has per-process AMX permission worth refusing."""
    return sys.platform.startswith("linux") and platform.machine().lower() in {"x86_64", "amd64"}


def _bpf_program() -> bytes:
    def insn(code: int, jt: int, jf: int, k: int) -> bytes:
        return struct.pack("=HBBI", code, jt, jf, k)

    return b"".join(
        [
            insn(_LD_ABS, 0, 0, _OFF_ARCH),
            insn(_JEQ_K, 0, 5, _AUDIT_ARCH_X86_64),
            insn(_LD_ABS, 0, 0, _OFF_NR),
            insn(_JEQ_K, 0, 3, _NR_ARCH_PRCTL),
            insn(_LD_ABS, 0, 0, _OFF_ARG0),
            insn(_JEQ_K, 0, 1, ARCH_REQ_XCOMP_PERM),
            insn(_RET_K, 0, 0, _SECCOMP_RET_ERRNO | errno.EPERM),
            insn(_RET_K, 0, 0, _SECCOMP_RET_ALLOW),
        ]
    )


def _install_filter() -> bool:
    """Load the filter on every thread (TSYNC), else on this thread. True on success."""
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    program = _bpf_program()
    buffer = ctypes.create_string_buffer(program, len(program))

    class SockFprog(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]

    fprog = SockFprog(len(program) // 8, ctypes.cast(buffer, ctypes.c_void_p))
    if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        return False
    flags = ctypes.c_ulong(_SECCOMP_FILTER_FLAG_TSYNC)
    if libc.syscall(_NR_SECCOMP, _SECCOMP_SET_MODE_FILTER, flags, ctypes.byref(fprog)) == 0:
        return True
    return libc.prctl(_PR_SET_SECCOMP, _SECCOMP_MODE_FILTER, ctypes.byref(fprog), 0, 0) == 0


def install_guard() -> bool:
    """Refuse ``ARCH_REQ_XCOMP_PERM`` for this process. Idempotent; never raises.

    Returns True when the filter is in place. False means skipped (another
    platform) or failed; ``check_amx_refused`` decides what that means.
    """
    global _INSTALLED
    if not amx_guard_applies():
        return False
    with _LOCK:
        if _INSTALLED:
            return True
        try:
            ok = bool(_install_filter())
        except Exception:
            ok = False
        _INSTALLED = ok
        return ok


def _arch_prctl_get_mask() -> tuple[int, int]:
    """``arch_prctl(ARCH_GET_XCOMP_PERM)`` as ``(mask, errno)``; errno 0 is success."""
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    mask = ctypes.c_uint64(0)
    ctypes.set_errno(0)
    if libc.syscall(_NR_ARCH_PRCTL, ARCH_GET_XCOMP_PERM, ctypes.byref(mask)) == 0:
        return int(mask.value), 0
    return 0, int(ctypes.get_errno()) or errno.EIO


def check_amx_refused(strategy: str = "OpenEcg") -> None:
    """Raise ``DelineatorUnavailable`` if this process may use AMX tiles.

    Reads the kernel state, so it holds whatever happened to the install.
    ``EINVAL`` means the kernel has no dynamic xfeatures: AMX is unusable, safe.
    Any other error is not a proof of safety, so it raises too.
    """
    if not amx_guard_applies():
        return
    from delineation.errors import DelineatorUnavailable

    mask, err = _arch_prctl_get_mask()
    if err == errno.EINVAL:
        return
    if err:
        raise DelineatorUnavailable(
            f"cannot read AMX tile permission (errno {err}); refusing to run OpenECG",
            strategy=strategy,
        )
    if mask & _XTILEDATA_MASK:
        raise DelineatorUnavailable(
            "AMX tile permission is granted in this process; restart it",
            strategy=strategy,
        )


def import_onnxruntime() -> Any:
    """Install the guard once, then import and return ``onnxruntime``.

    Raises ``ImportError`` exactly as ``import onnxruntime`` does.
    """
    install_guard()
    import onnxruntime

    return onnxruntime
