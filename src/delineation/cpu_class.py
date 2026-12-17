"""CPU class is the kernel ONNX Runtime's MLAS actually dispatches.

The labels follow the MLAS ladder in the pinned onnxruntime (1.31.1). The x86
split is the same one documented for MLAS 1.21: AVX512-VNNI and AMX int8
MatMulInteger results are bit-identical in int32, so AMX folds into
``x86_64+avx512-vnni``. 256-bit AVX-VNNI (CPUID leaf 7, subleaf 1, EAX bit 4)
is a separate class from saturating AVX2. When that bit cannot be read, an
AVX2 machine without AVX-512 is ``x86_64+avx2+unknown-vnni``.

On arm64, NEON is the base. SME (or SME2) selects different fp32 GEMM and Conv
kernels, and SVE selects different Erf, Exp, and Softmax kernels. A machine
whose flags cannot be read is ``<arch>+unknown`` or ``arm64+neon+unknown``.
That string is a caveat on comparisons, never a self-refusal. Two equal
strings, including two unknowns, are the same class.

``numpy``'s ``__cpu_features__`` already applies CPUID plus the OS XCR0
enablement on Linux, Windows, and macOS. It does not report 256-bit AVX-VNNI,
so that bit is read from CPUID. Linux also accepts the ``avx_vnni`` flag in
``/proc/cpuinfo``.
"""

from __future__ import annotations

import ctypes
import os
import platform
import sys
from pathlib import Path
from typing import Mapping

# Bump this when the pinned onnxruntime version changes the MLAS ladder.
CPU_CLASS_SCHEME = "mlas-1.31.1"
LEGACY_CPU_CLASS_SCHEMES = frozenset({"mlas-1.21"})

_AVX2 = 40
_AVX512F = 41
_AVX_VNNI_BIT = 4
_PAGE_READWRITE = 0x04
_PAGE_EXECUTE_READ = 0x20
_MEM_COMMIT = 0x1000
_MEM_RESERVE = 0x2000
_MEM_RELEASE = 0x8000
CPUINFO_PATH = Path("/proc/cpuinfo")

# System V: void cpuid(uint32 leaf, uint32 subleaf, uint32 *out)
# CPUID overwrites rdx, so the output pointer is parked in r8 first.
# push rbx; mov r8, rdx; mov eax, edi; mov ecx, esi; cpuid;
# mov [r8], eax; mov [r8+4], ebx; mov [r8+8], ecx; mov [r8+12], edx; pop rbx; ret
_SYSV_CPUID = bytes((
    0x53,
    0x49, 0x89, 0xD0,
    0x89, 0xF8,
    0x89, 0xF1,
    0x0F, 0xA2,
    0x41, 0x89, 0x00,
    0x41, 0x89, 0x58, 0x04,
    0x41, 0x89, 0x48, 0x08,
    0x41, 0x89, 0x50, 0x0C,
    0x5B,
    0xC3,
))

# Windows x64: leaf in ecx, subleaf in edx, out in r8.
# push rbx; mov eax, ecx; mov ecx, edx; cpuid;
# mov [r8], eax; mov [r8+4], ebx; mov [r8+8], ecx; mov [r8+12], edx; pop rbx; ret
_WIN_CPUID = bytes((
    0x53,
    0x89, 0xC8,
    0x89, 0xD1,
    0x0F, 0xA2,
    0x41, 0x89, 0x00,
    0x41, 0x89, 0x58, 0x04,
    0x41, 0x89, 0x48, 0x08,
    0x41, 0x89, 0x50, 0x0C,
    0x5B,
    0xC3,
))

_CPUID_FN = None
_CPUID_READY = False


def cpu_class_scheme() -> str:
    return CPU_CLASS_SCHEME


def _arch() -> str:
    machine = platform.machine().lower()
    if machine in {"amd64", "x86_64", "x64"}:
        return "x86_64"
    if machine in {"arm64", "aarch64"}:
        return "arm64"
    return machine or "unknown"


def _host_is_x86_64() -> bool:
    """The CPU we can execute, not a monkeypatched ``platform.machine``."""
    try:
        machine = os.uname().machine.lower()
    except AttributeError:
        machine = platform.machine().lower()
    return machine in {"amd64", "x86_64", "x64"}


def _numpy_features() -> dict[str, bool]:
    """OS-enabled features. An import failure is an empty dict, not a crash."""
    module = None
    for name in ("numpy._core._multiarray_umath", "numpy.core._multiarray_umath"):
        try:
            module = __import__(name, fromlist=["__cpu_features__"])
            break
        except ImportError:
            continue
    raw = getattr(module, "__cpu_features__", None) if module is not None else None
    if not isinstance(raw, Mapping):
        return {}
    return {
        "avx2": bool(raw.get("AVX2")),
        "fma3": bool(raw.get("FMA3")),
        "avx512f": bool(raw.get("AVX512F")),
        "avx512vnni": bool(raw.get("AVX512VNNI")),
        # AVX512_SPR is numpy's AVX512-FP16 group, not AMX. Folding it into
        # amx_int8 is harmless: both land on x86_64+avx512-vnni.
        "amx_int8": bool(raw.get("AMX_INT8") or raw.get("AVX512_SPR")),
    }


def _read_cpuinfo() -> str | None:
    path = CPUINFO_PATH
    try:
        if not path.is_file():
            return None
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _proc_flags() -> set[str] | None:
    text = _read_cpuinfo()
    if text is None:
        return None
    for line in text.splitlines():
        if line.lower().startswith("flags"):
            _name, _sep, flags = line.partition(":")
            return {flag.strip().lower() for flag in flags.split() if flag.strip()}
    return set()


def arm_features_from_cpuinfo(text: str) -> dict[str, bool] | None:
    """SME and SVE from an ARM ``Features`` line. No such line means unread."""
    for line in str(text or "").splitlines():
        if not line.lower().startswith("features"):
            continue
        _name, _sep, flags = line.partition(":")
        tokens = {flag.strip().lower() for flag in flags.split() if flag.strip()}
        return {
            "sme": "sme" in tokens or "sme2" in tokens,
            "sve": "sve" in tokens or "sve2" in tokens,
        }
    return None


def _linux_arm_features() -> dict[str, bool] | None:
    text = _read_cpuinfo()
    if text is None:
        return None
    return arm_features_from_cpuinfo(text)


def _sysctl_int(name: str) -> int | None:
    """One Darwin sysctl integer. A missing libc or key is unread, not zero."""
    if sys.platform != "darwin":
        return None
    try:
        libc = ctypes.CDLL("libc.dylib", use_errno=True)
        fn = libc.sysctlbyname
        fn.argtypes = [
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        fn.restype = ctypes.c_int
        value = ctypes.c_int(0)
        size = ctypes.c_size_t(ctypes.sizeof(value))
        if fn(name.encode("ascii"), ctypes.byref(value), ctypes.byref(size), None, 0) != 0:
            return None
        return int(value.value)
    except (OSError, AttributeError):
        return None


def _darwin_arm_features() -> dict[str, bool] | None:
    """SME and SVE from ``hw.optional.arm.*``. A failed sysctl is unread."""
    if _sysctl_int("hw.optional.arm64") is None and _sysctl_int("hw.ncpu") is None:
        return None
    sme = _sysctl_int("hw.optional.arm.FEAT_SME")
    sme2 = _sysctl_int("hw.optional.arm.FEAT_SME2")
    sve = _sysctl_int("hw.optional.arm.FEAT_SVE")
    return {"sme": bool(sme or sme2), "sve": bool(sve)}


def arm_class_from_features(features: Mapping[str, bool] | None) -> str:
    """``arm64+neon``, plus ``sme`` and ``sve`` when those kernels can differ."""
    if features is None:
        return "arm64+neon+unknown"
    label = "arm64+neon"
    if features.get("sme"):
        label += "+sme"
    if features.get("sve"):
        label += "+sve"
    return label


def _windows_api_flags() -> set[str] | None:
    """AVX2 and AVX512F from the OS. VNNI is not a processor feature id."""
    if sys.platform != "win32":
        return None
    try:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        present = kernel.IsProcessorFeaturePresent
        present.argtypes = [ctypes.c_uint]
        present.restype = ctypes.c_bool
        flags: set[str] = set()
        if present(_AVX2):
            flags.add("avx2")
        if present(_AVX512F):
            flags.add("avx512f")
        return flags
    except (OSError, AttributeError, ImportError):
        return None


class _WindowsCpuidUnavailable(Exception):
    """kernel32 cannot be loaded. The caller may use another probe."""


def _kernel32():
    loader = getattr(ctypes, "WinDLL", None)
    if loader is None:
        raise _WindowsCpuidUnavailable()
    try:
        kernel = loader("kernel32", use_last_error=True)
    except (OSError, AttributeError) as exc:
        raise _WindowsCpuidUnavailable() from exc
    kernel.VirtualAlloc.restype = ctypes.c_void_p
    kernel.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32]
    kernel.VirtualProtect.restype = ctypes.c_int
    kernel.VirtualProtect.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    kernel.VirtualFree.restype = ctypes.c_int
    kernel.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]
    return kernel


def _run_windows_stub(code: bytes, invoke):
    """Run ``invoke(address)`` on an RW page flipped to RX, then free the page.

    ``VirtualAlloc`` is read-write. ``VirtualProtect`` makes it read-execute.
    ``VirtualFree`` runs on the way out, including when protection or the call fails.
    """
    kernel = _kernel32()
    address = kernel.VirtualAlloc(None, 4096, _MEM_COMMIT | _MEM_RESERVE, _PAGE_READWRITE)
    if not address:
        return None
    try:
        ctypes.memmove(address, code, len(code))
        previous = ctypes.c_uint32(0)
        if not kernel.VirtualProtect(address, 4096, _PAGE_EXECUTE_READ, ctypes.byref(previous)):
            return None
        return invoke(address)
    finally:
        kernel.VirtualFree(address, 0, _MEM_RELEASE)


def _cpuid_windows(leaf: int, subleaf: int) -> tuple[int, int, int, int] | None:
    proto = ctypes.CFUNCTYPE(None, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32))

    def invoke(address):
        out = (ctypes.c_uint32 * 4)()
        proto(address)(ctypes.c_uint32(int(leaf)), ctypes.c_uint32(int(subleaf)), out)
        return tuple(int(out[index]) for index in range(4))

    try:
        return _run_windows_stub(_WIN_CPUID, invoke)
    except _WindowsCpuidUnavailable:
        raise
    except (OSError, AttributeError, ValueError, TypeError):
        return None


def _load_cpuid():
    """Callable ``(leaf, subleaf, out)`` or None when the stub cannot run.

    Windows allocates per call in ``_cpuid_windows`` and does not use this cache.
    """
    if not _host_is_x86_64() or sys.platform == "win32":
        return None
    code = _SYSV_CPUID
    proto = ctypes.CFUNCTYPE(None, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32))
    try:
        import mmap

        mem = mmap.mmap(-1, 4096, prot=mmap.PROT_READ | mmap.PROT_WRITE)
        mem.write(code)
        buf = (ctypes.c_char * 4096).from_buffer(mem)
        address = ctypes.addressof(buf)
        libc = ctypes.CDLL(None, use_errno=True)
        mprotect = libc.mprotect
        mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        mprotect.restype = ctypes.c_int
        page = address & ~0xFFF
        if mprotect(page, 4096, mmap.PROT_READ | mmap.PROT_EXEC) != 0:
            return None
        fn = proto(address)
        fn._keep = mem
        return fn
    except (OSError, AttributeError, ValueError, TypeError, BufferError):
        return None


def _cpuid_function():
    global _CPUID_FN, _CPUID_READY
    if not _CPUID_READY:
        _CPUID_READY = True
        _CPUID_FN = _load_cpuid()
    return _CPUID_FN


def _cpuid(leaf: int, subleaf: int) -> tuple[int, int, int, int] | None:
    """EAX, EBX, ECX, EDX for one leaf. None when the instruction cannot run."""
    if sys.platform == "win32":
        try:
            return _cpuid_windows(leaf, subleaf)
        except _WindowsCpuidUnavailable:
            pass
    fn = _cpuid_function()
    if fn is None:
        return None
    try:
        out = (ctypes.c_uint32 * 4)()
        fn(ctypes.c_uint32(int(leaf)), ctypes.c_uint32(int(subleaf)), out)
        return tuple(int(out[index]) for index in range(4))
    except (OSError, ValueError, TypeError):
        return None


def avx_vnni_from_eax(eax: int) -> bool:
    """CPUID leaf 7 subleaf 1 EAX bit 4 is AVX-VNNI."""
    return bool(int(eax) & (1 << _AVX_VNNI_BIT))


def _apply_avx_vnni(features: dict[str, bool]) -> None:
    """Record the CPUID bit when it can be read. A failure leaves the key absent."""
    regs = _cpuid(7, 1)
    if regs is None:
        return
    features["avx_vnni"] = avx_vnni_from_eax(regs[0])


def _merge_flag(features: dict[str, bool], name: str, present: bool) -> None:
    if present:
        features[name] = True


def _linux_dispatch_features() -> dict[str, bool] | None:
    features = _numpy_features()
    proc = _proc_flags()
    if proc is None and not features and _cpuid(0, 0) is None:
        return None
    if proc is not None:
        _merge_flag(features, "avx2", "avx2" in proc)
        _merge_flag(features, "fma3", "fma" in proc)
        _merge_flag(features, "avx512f", "avx512f" in proc)
        _merge_flag(features, "avx512vnni", "avx512_vnni" in proc or "avx512vnni" in proc)
        _merge_flag(features, "amx_int8", "amx_int8" in proc or "amx-int8" in proc)
        features["avx_vnni"] = "avx_vnni" in proc or "avxvnni" in proc
    _apply_avx_vnni(features)
    return features


def _windows_dispatch_features() -> dict[str, bool] | None:
    features = _numpy_features()
    api = _windows_api_flags()
    if api is None and not features and _cpuid(0, 0) is None:
        return None
    if api is not None:
        _merge_flag(features, "avx2", "avx2" in api)
        _merge_flag(features, "avx512f", "avx512f" in api)
        if "avx2" in api and "fma3" not in features:
            features["fma3"] = True
    _apply_avx_vnni(features)
    features.setdefault("fma3", False)
    return features


def _darwin_dispatch_features() -> dict[str, bool] | None:
    features = _numpy_features()
    if not features and _cpuid(0, 0) is None:
        return None
    _apply_avx_vnni(features)
    features.setdefault("fma3", False)
    return features


def class_from_dispatch(features: Mapping[str, bool]) -> str:
    """Map OS-enabled feature bits onto the pinned ORT MLAS class ladder.

    A missing ``avx_vnni`` key means the bit was not read. That is
    ``x86_64+avx2+unknown-vnni``, not a claim that the bit is off.
    """
    avx2 = bool(features.get("avx2")) and bool(features.get("fma3"))
    avx512 = bool(features.get("avx512f"))
    vnni512 = bool(features.get("avx512vnni"))
    amx = bool(features.get("amx_int8"))
    if amx or (avx512 and vnni512):
        return "x86_64+avx512-vnni"
    if avx512:
        return "x86_64+avx512"
    if avx2 and features.get("avx_vnni") is True:
        return "x86_64+avx2-vnni"
    if avx2 and "avx_vnni" not in features:
        return "x86_64+avx2+unknown-vnni"
    if avx2:
        return "x86_64+avx2"
    return "x86_64+baseline"


def cpu_class() -> str:
    """Dispatch class when the probe ran, otherwise ``<arch>+unknown``."""
    machine = _arch()
    if machine == "arm64":
        if sys.platform == "darwin":
            arm = _darwin_arm_features()
        elif sys.platform == "win32":
            # Windows has no stable public id for SME. Unread stays a caveat.
            arm = None
        else:
            arm = _linux_arm_features()
        return arm_class_from_features(arm)
    if machine != "x86_64":
        return f"{machine}+unknown"
    if sys.platform == "win32":
        features = _windows_dispatch_features()
    elif sys.platform == "darwin":
        features = _darwin_dispatch_features()
    else:
        features = _linux_dispatch_features()
    if features is None:
        return "x86_64+unknown"
    return class_from_dispatch(features)
