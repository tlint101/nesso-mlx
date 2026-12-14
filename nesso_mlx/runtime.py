# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nesso-mlx contributors

"""Hardware-adaptive MLX runtime, precision dispatch, and memory management."""

from __future__ import annotations

import gc
import importlib.metadata
import math
import platform
import re
import sys
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, TypeVar

LINUX_BACKEND_INSTALL_HINT = (
    "No MLX Linux compute backend is installed. Install exactly one backend extra:\n"
    '  NVIDIA CUDA 12: pip install "nesso-mlx[cuda12]"  (or: uv add nesso-mlx --extra cuda12)\n'
    '  NVIDIA CUDA 13: pip install "nesso-mlx[cuda13]"  (or: uv add nesso-mlx --extra cuda13)\n'
    '  Linux CPU only: pip install "nesso-mlx[cpu]"     (or: uv add nesso-mlx --extra cpu)'
)


def format_linux_missing_backend_error(detail: str | None = None) -> str:
    """Build an actionable Linux install-hint message when bare `mlx` has no backend."""
    if detail:
        return f"MLX compute backend unavailable on Linux ({detail}).\n{LINUX_BACKEND_INSTALL_HINT}"
    return LINUX_BACKEND_INSTALL_HINT


try:
    import mlx.core as mx
except (ImportError, OSError) as _mlx_import_exc:  # pragma: no cover - bare Linux guard
    if sys.platform.startswith("linux"):
        raise ImportError(
            format_linux_missing_backend_error(str(_mlx_import_exc))
        ) from _mlx_import_exc
    raise

DeviceKind = Literal["gpu", "cpu"]
BackendKind = Literal["metal", "cuda", "cpu"]
BackendRequest = Literal["auto", "metal", "cuda", "cpu"]
MemoryTier = Literal["cpu", "tier_16gb", "tier_24_32gb", "tier_48gb_plus"]
PrecisionMode = Literal["fp32", "fp16", "bf16"]
PrecisionRequest = Literal["auto", "fp32", "fp16", "bf16"]

T = TypeVar("T")

_GIB = 1024**3
_TIER_16GB_MAX_WORKING_SET = 14 * _GIB
_TIER_24_32GB_MAX_WORKING_SET = 30 * _GIB
_CUDA_TIER_16GB_MAX_VRAM = 18 * _GIB
_CUDA_TIER_24_32GB_MAX_VRAM = 36 * _GIB
_MAX_CACHE_LIMIT_BYTES = 32 * _GIB
_DEFAULT_CLEAR_THRESHOLD_RATIO = 0.75
_VALID_BACKEND_REQUESTS = frozenset({"auto", "metal", "cuda", "cpu"})
_VALID_BACKENDS = frozenset({"metal", "cuda", "cpu"})
_VALID_PRECISION_REQUESTS = frozenset({"auto", "fp32", "fp16", "bf16"})
_LINUX_MLX_BACKEND_DISTS = ("mlx-cpu", "mlx-cuda-12", "mlx-cuda-13", "mlx-cuda")
_APPLE_GPU_GEN_RE = re.compile(r"applegpu_g(\d+)", re.IGNORECASE)
_CUDA_SM_COMPACT_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:sm|cc|compute)_?(\d{2,3})[a-z]?(?:$|[^a-z0-9])",
    re.IGNORECASE,
)
_CUDA_DOTTED_RE = re.compile(
    r"^(?:(?:sm|cc|compute|cuda)[\s_-]*)?(\d{1,2})\.(\d)[a-z]?$",
    re.IGNORECASE,
)
_CUDA_DOTTED_TAGGED_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:sm|cc|compute|cuda)[\s_-]*(\d{1,2})\.(\d)[a-z]?(?:$|[^a-z0-9])",
    re.IGNORECASE,
)


def has_linux_mlx_backend() -> bool:
    """Return True if a Linux MLX backend distribution (`mlx-cpu` / `mlx-cuda-*`) is installed."""
    for dist_name in _LINUX_MLX_BACKEND_DISTS:
        try:
            importlib.metadata.distribution(dist_name)
            return True
        except importlib.metadata.PackageNotFoundError:
            continue
    return False


def is_cuda_available() -> bool:
    """Return True if MLX's official NVIDIA CUDA backend is available."""
    cuda_mod = getattr(mx, "cuda", None)
    is_avail = getattr(cuda_mod, "is_available", None)
    if not callable(is_avail):
        return False
    try:
        return bool(is_avail())
    except (RuntimeError, ValueError, AttributeError):
        return False


def is_metal_backend(device: mx.Device | mx.DeviceType | None = None) -> bool:
    """Return True if the active (or specified) MLX device is an Apple Silicon Metal GPU."""
    if is_cuda_available():
        return False
    try:
        if device is None:
            return mx.default_device().type == mx.gpu
        is_gpu_target = device == mx.gpu or (
            isinstance(device, mx.Device) and device.type == mx.gpu
        )
        if not is_gpu_target:
            return False
        is_avail = getattr(mx, "is_available", None)
        if callable(is_avail):
            return bool(is_avail(device))
        return mx.default_device().type == mx.gpu
    except (RuntimeError, ValueError, AttributeError):
        return False


def parse_cuda_compute_capability(arch: str) -> tuple[int, int] | None:
    """Parse an NVIDIA compute capability string (e.g. `sm_89`, `cc_86`, `9.0`) -> `(major, minor)`."""
    if not arch:
        return None
    stripped = arch.strip()
    if not stripped:
        return None

    match = _CUDA_SM_COMPACT_RE.search(stripped)
    if match is not None:
        code = int(match.group(1))
        major, minor = divmod(code, 10)
        if major > 0:
            return (major, minor)
        return None

    for pattern in (_CUDA_DOTTED_RE, _CUDA_DOTTED_TAGGED_RE):
        dotted = pattern.search(stripped)
        if dotted is not None:
            major = int(dotted.group(1))
            minor = int(dotted.group(2))
            if major > 0:
                return (major, minor)
            return None

    return None


def _infer_backend(
    device_type: DeviceKind,
    device_name: str,
    architecture: str,
) -> BackendKind:
    if device_type == "cpu":
        return "cpu"
    lower_name = device_name.lower()
    lower_arch = architecture.lower()
    if (
        parse_cuda_compute_capability(architecture) is not None
        or "nvidia" in lower_name
        or "cuda" in lower_name
        or "cuda" in lower_arch
    ):
        return "cuda"
    return "metal"


@dataclass(frozen=True)
class DeviceProfile:
    """Normalized description of the active MLX execution device."""

    device_type: DeviceKind
    device_name: str
    architecture: str
    memory_size: int
    max_recommended_working_set_size: int
    backend: BackendKind

    def __init__(
        self,
        device_type: DeviceKind,
        device_name: str,
        architecture: str,
        memory_size: int,
        max_recommended_working_set_size: int,
        backend: BackendKind | None = None,
    ) -> None:
        resolved_backend: BackendKind = (
            _infer_backend(device_type, device_name, architecture)
            if backend is None
            else backend
        )
        if resolved_backend not in _VALID_BACKENDS:
            raise ValueError(
                f"Unsupported backend {resolved_backend!r}; expected 'metal', 'cuda', or 'cpu'."
            )
        if device_type == "cpu" and resolved_backend != "cpu":
            raise ValueError(
                f"Conflicting device_type='cpu' with backend={resolved_backend!r}."
            )
        if device_type == "gpu" and resolved_backend == "cpu":
            raise ValueError("Conflicting device_type='gpu' with backend='cpu'.")

        object.__setattr__(self, "device_type", device_type)
        object.__setattr__(self, "device_name", device_name)
        object.__setattr__(self, "architecture", architecture)
        object.__setattr__(self, "memory_size", memory_size)
        object.__setattr__(
            self,
            "max_recommended_working_set_size",
            max_recommended_working_set_size,
        )
        object.__setattr__(self, "backend", resolved_backend)

    @property
    def is_gpu(self) -> bool:
        """Whether the active device is a GPU (Apple Metal or NVIDIA CUDA)."""
        return self.device_type == "gpu"

    @property
    def is_metal(self) -> bool:
        """Whether the active backend is Apple Silicon Metal."""
        return self.backend == "metal"

    @property
    def is_cuda(self) -> bool:
        """Whether the active backend is Linux NVIDIA CUDA."""
        return self.backend == "cuda"

    @property
    def supports_metal_kernels(self) -> bool:
        """Whether portable MSL 3.1 custom Metal shaders can execute on this device."""
        return self.backend == "metal"

    @property
    def gpu_generation(self) -> int | None:
        """Apple Silicon GPU generation number (13=M1, 14=M2, 15=M3, 16=M4, 17=M5+)."""
        if not self.is_metal:
            return None
        match = _APPLE_GPU_GEN_RE.search(self.architecture)
        if match is None:
            return None
        return int(match.group(1))

    @property
    def cuda_compute_capability(self) -> tuple[int, int] | None:
        """NVIDIA CUDA compute capability `(major, minor)` (e.g. `(8, 9)` for `sm_89`)."""
        if not self.is_cuda:
            return None
        return parse_cuda_compute_capability(self.architecture)

    @property
    def supports_native_bf16(self) -> bool:
        """Whether the active GPU supports native (non-emulated) bfloat16."""
        if self.is_metal:
            gen = self.gpu_generation
            return gen is not None and gen >= 15
        if self.is_cuda:
            cc = self.cuda_compute_capability
            return cc is not None and cc >= (8, 0)
        return False

    @property
    def effective_working_set_bytes(self) -> int:
        """Effective GPU memory budget in bytes (`max_recommended_working_set_size` if > 0 else discrete VRAM)."""
        if not self.is_gpu:
            return 0
        if self.max_recommended_working_set_size > 0:
            return self.max_recommended_working_set_size
        if self.is_cuda and self.memory_size > 0:
            return self.memory_size
        return 0

    @property
    def memory_tier(self) -> MemoryTier:
        """Hardware-adaptive memory tier (unified Metal RAM or discrete NVIDIA VRAM)."""
        budget = self.effective_working_set_bytes
        if not self.is_gpu or budget <= 0:
            return "cpu"
        if self.is_cuda:
            if budget <= _CUDA_TIER_16GB_MAX_VRAM:
                return "tier_16gb"
            if budget <= _CUDA_TIER_24_32GB_MAX_VRAM:
                return "tier_24_32gb"
            return "tier_48gb_plus"
        if budget < _TIER_16GB_MAX_WORKING_SET:
            return "tier_16gb"
        if budget < _TIER_24_32GB_MAX_WORKING_SET:
            return "tier_24_32gb"
        return "tier_48gb_plus"

    @property
    def recommended_cache_limit_bytes(self) -> int:
        """Recommended MLX buffer cache limit in bytes (0 on CPU)."""
        tier = self.memory_tier
        budget = self.effective_working_set_bytes
        if tier == "cpu" or budget <= 0:
            return 0
        if tier == "tier_16gb":
            return int(0.25 * budget)
        if tier == "tier_24_32gb":
            return int(0.40 * budget)
        return min(int(0.50 * budget), _MAX_CACHE_LIMIT_BYTES)

    @property
    def skip_inter_ligand_clear_cache(self) -> bool:
        """Whether routine inter-ligand cache clearing should be skipped."""
        return self.memory_tier == "tier_48gb_plus"

    def should_unload_esm(self, seq_len: int | None = None) -> bool:
        """Whether ESM-2 weights should be unloaded after embedding extraction."""
        tier = self.memory_tier
        if tier == "tier_16gb":
            return True
        if tier == "tier_24_32gb":
            return seq_len is not None and seq_len > 1500
        return False

    def to_dict(self) -> dict[str, str | int | bool | None]:
        """Serialize profile metadata for diagnostics (e.g. `nesso-mlx doctor`)."""
        cc = self.cuda_compute_capability
        return {
            "backend": self.backend,
            "device_type": self.device_type,
            "device_name": self.device_name,
            "architecture": self.architecture,
            "memory_size": self.memory_size,
            "max_recommended_working_set_size": self.max_recommended_working_set_size,
            "effective_working_set_bytes": self.effective_working_set_bytes,
            "gpu_generation": self.gpu_generation,
            "cuda_compute_capability": f"{cc[0]}.{cc[1]}" if cc is not None else None,
            "supports_native_bf16": self.supports_native_bf16,
            "supports_metal_kernels": self.supports_metal_kernels,
            "memory_tier": self.memory_tier,
            "recommended_cache_limit_bytes": self.recommended_cache_limit_bytes,
        }


def _safe_int(value: object) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return max(0, value)
    if isinstance(value, str):
        try:
            return max(0, int(value))
        except ValueError:
            return 0
    return 0


def detect_device_profile(
    device: mx.Device | mx.DeviceType | None = None,
) -> DeviceProfile:
    """Inspect the active MLX device across Apple Metal, Linux NVIDIA CUDA, and CPU.

    Avoids deprecated `mx.metal.*` APIs, cleanly supports `mx.cpu` fallback on CI
    and virtualized runners, and emits an actionable install hint when bare Linux
    `mlx` is installed without `mlx-cpu` or `mlx-cuda-*`.
    """
    fallback_arch = platform.machine() or "unknown"

    if device is None:
        try:
            active_device = mx.default_device()
            is_gpu = active_device.type == mx.gpu
        except (RuntimeError, ValueError, AttributeError, OSError) as exc:
            if sys.platform.startswith("linux") and not has_linux_mlx_backend():
                raise RuntimeError(
                    format_linux_missing_backend_error(str(exc))
                ) from exc
            return DeviceProfile(
                device_type="cpu",
                device_name="CPU",
                architecture=fallback_arch,
                memory_size=0,
                max_recommended_working_set_size=0,
                backend="cpu",
            )
        if sys.platform.startswith("linux") and not has_linux_mlx_backend():
            is_avail = getattr(mx, "is_available", None)
            if callable(is_avail):
                try:
                    if not is_avail(mx.cpu) and not is_avail(mx.gpu):
                        raise RuntimeError(format_linux_missing_backend_error())
                except (ValueError, AttributeError):
                    pass
        try:
            info = mx.device_info()
        except (RuntimeError, ValueError, AttributeError):
            info = {}
    else:
        is_gpu = device == mx.gpu or (
            isinstance(device, mx.Device) and device.type == mx.gpu
        )
        try:
            info = mx.device_info(device)
        except (RuntimeError, ValueError, AttributeError):
            info = {}

    device_type: DeviceKind = "gpu" if is_gpu else "cpu"
    backend: BackendKind = (
        "cpu" if not is_gpu else ("cuda" if is_cuda_available() else "metal")
    )
    default_name = (
        "CUDA GPU"
        if backend == "cuda"
        else ("Metal GPU" if backend == "metal" else "CPU")
    )
    device_name = str(info.get("device_name") or default_name)
    architecture = str(info.get("architecture") or fallback_arch)
    memory_size = _safe_int(info.get("memory_size", info.get("total_memory", 0)))
    max_working_set = (
        _safe_int(info.get("max_recommended_working_set_size", 0)) if is_gpu else 0
    )

    return DeviceProfile(
        device_type=device_type,
        device_name=device_name,
        architecture=architecture,
        memory_size=memory_size,
        max_recommended_working_set_size=max_working_set,
        backend=backend,
    )


def resolve_backend(
    requested: str = "auto",
    profile: DeviceProfile | None = None,
) -> tuple[BackendKind, DeviceProfile]:
    """Resolve the active compute backend (`'auto'`, `'metal'`, `'cuda'`, `'cpu'`).

    - `'auto'` selects the detected active backend (`'metal'`, `'cuda'`, or `'cpu'`).
    - `'cpu'` on a GPU host returns a CPU `DeviceProfile` so the caller executes
      under `mx.stream(mx.cpu)` without mutating global MLX default device state.
    - `'cuda'` without CUDA or `'metal'` without Metal raises a clear `RuntimeError`
      with actionable installation instructions.
    """
    normalized = requested.strip().lower()
    if normalized not in _VALID_BACKEND_REQUESTS:
        raise ValueError(
            f"Unsupported backend {requested!r}; expected one of 'auto', 'metal', 'cuda', 'cpu'."
        )

    active_profile = profile if profile is not None else detect_device_profile()

    if normalized == "auto":
        return active_profile.backend, active_profile

    if normalized == "cpu":
        if active_profile.backend == "cpu":
            return "cpu", active_profile
        if profile is None:
            return "cpu", detect_device_profile(mx.cpu)
        return (
            "cpu",
            DeviceProfile(
                device_type="cpu",
                device_name="CPU",
                architecture=platform.machine() or "unknown",
                memory_size=0,
                max_recommended_working_set_size=0,
                backend="cpu",
            ),
        )

    if normalized == "cuda":
        if active_profile.backend == "cuda":
            return "cuda", active_profile
        if profile is None and is_cuda_available():
            gpu_profile = detect_device_profile(mx.gpu)
            if gpu_profile.backend == "cuda":
                return "cuda", gpu_profile
        raise RuntimeError(
            f"CUDA backend requested, but active MLX backend is {active_profile.backend!r} "
            f"({active_profile.device_name}). On Linux with an NVIDIA GPU, install "
            'pip install "nesso-mlx[cuda12]" (or "nesso-mlx[cuda13]" / '
            '"uv add nesso-mlx --extra cuda12") and ensure NVIDIA CUDA drivers are active.'
        )

    # normalized == "metal"
    if active_profile.backend == "metal":
        return "metal", active_profile
    if profile is None and is_metal_backend(mx.gpu):
        gpu_profile = detect_device_profile(mx.gpu)
        if gpu_profile.backend == "metal":
            return "metal", gpu_profile
    raise RuntimeError(
        f"Metal backend requested, but active MLX backend is {active_profile.backend!r} "
        f"({active_profile.device_name}). Metal requires Apple Silicon macOS (arm64) "
        'with MLX installed ("pip install nesso-mlx" or "uv add nesso-mlx").'
    )


def resolve_precision(
    requested: str = "auto",
    profile: DeviceProfile | None = None,
    *,
    allow_auto_bf16: bool = False,
    phase2_fp16_validated: bool = True,
) -> PrecisionMode:
    """Resolve the compute precision for `Nesso` execution.

    Safety rules:
    - On `mx.cpu`, always resolves to `"fp32"`.
    - Explicit `"fp32"`, `"fp16"`, `"bf16"` requests are honored on Metal and CUDA
      GPUs (with a warning when `"bf16"` is requested on M1/M2 or pre-Ampere
      NVIDIA GPUs with `SM < 8.0`).
    - Under `"auto"` on Metal (`applegpu_g13+`) and NVIDIA CUDA GPUs, Phase 2
      defaults to AMP `"fp16"` (`phase2_fp16_validated=True`) with runtime
      NaN/Inf -> `"fp32"` fallback. Setting `allow_auto_bf16=True` selects
      native `"bf16"` on Apple M3+ (`applegpu_g15+`) and NVIDIA Ampere+ (`SM >= 8.0`).
      Setting `phase2_fp16_validated=False` restores strict Phase 1 `"fp32"` auto mode.
    """
    normalized = requested.strip().lower()
    if normalized not in _VALID_PRECISION_REQUESTS:
        raise ValueError(
            f"Unsupported precision {requested!r}; expected one of 'auto', 'fp32', 'fp16', 'bf16'."
        )

    active_profile = profile if profile is not None else detect_device_profile()

    if not active_profile.is_gpu:
        if normalized in {"fp16", "bf16"}:
            warnings.warn(
                f"Precision {normalized!r} requested on CPU device; falling back to 'fp32'.",
                UserWarning,
                stacklevel=2,
            )
        return "fp32"

    if normalized == "fp32":
        return "fp32"
    if normalized == "fp16":
        return "fp16"
    if normalized == "bf16":
        if (
            active_profile.is_metal
            and active_profile.gpu_generation is not None
            and active_profile.gpu_generation < 15
        ):
            warnings.warn(
                f"Precision 'bf16' requested on {active_profile.architecture} "
                "(M1/M2 emulates bfloat16 on GPU and is typically slower than fp16).",
                UserWarning,
                stacklevel=2,
            )
        elif (
            active_profile.is_cuda
            and active_profile.cuda_compute_capability is not None
            and active_profile.cuda_compute_capability < (8, 0)
        ):
            cc = active_profile.cuda_compute_capability
            warnings.warn(
                f"Precision 'bf16' requested on {active_profile.device_name} "
                f"({active_profile.architecture}, SM {cc[0]}.{cc[1]} < 8.0 lacks native "
                "Tensor Core bfloat16; prefer 'fp16' or 'fp32').",
                UserWarning,
                stacklevel=2,
            )
        return "bf16"

    # requested == "auto" on GPU (Metal or CUDA)
    if allow_auto_bf16 and active_profile.supports_native_bf16:
        return "bf16"

    if phase2_fp16_validated and (
        active_profile.gpu_generation is not None or active_profile.is_cuda
    ):
        return "fp16"

    return "fp32"


def precision_to_dtype(precision: PrecisionMode) -> mx.Dtype:
    """Map a resolved precision name to its corresponding `mx.Dtype`."""
    if precision == "fp32":
        return mx.float32
    if precision == "fp16":
        return mx.float16
    if precision == "bf16":
        return mx.bfloat16
    raise ValueError(f"Unsupported resolved precision: {precision!r}")


def dtype_to_precision(dtype: mx.Dtype) -> PrecisionMode:
    """Map a supported floating-point `mx.Dtype` back to a precision name."""
    if dtype == mx.float32:
        return "fp32"
    if dtype == mx.float16:
        return "fp16"
    if dtype == mx.bfloat16:
        return "bf16"
    raise ValueError(f"Unsupported MLX dtype for precision mapping: {dtype!r}")


def _collect_non_finite_checks(obj: Any, checks: list[mx.array]) -> bool:
    """Recursively collect MLX non-finite scalar checks; return True early on bad Python float."""
    if isinstance(obj, mx.array):
        if obj.size > 0 and mx.issubdtype(obj.dtype, mx.floating):
            checks.append(mx.any(mx.logical_not(mx.isfinite(obj))))
        return False
    if isinstance(obj, float):
        return not math.isfinite(obj)
    if isinstance(obj, dict):
        for value in obj.values():
            if _collect_non_finite_checks(value, checks):
                return True
        return False
    if isinstance(obj, (list, tuple)):
        for item in obj:
            if _collect_non_finite_checks(item, checks):
                return True
        return False
    return False


def has_non_finite(*arrays: Any) -> bool:
    """Return True if any floating-point `mx.array` or Python `float` contains NaN or Inf.

    Recursively inspects dicts, lists, and tuples while safely ignoring integer,
    boolean, empty, `None`, and string values.
    """
    checks: list[mx.array] = []
    for item in arrays:
        if _collect_non_finite_checks(item, checks):
            return True
    if not checks:
        return False
    combined = checks[0] if len(checks) == 1 else mx.any(mx.stack(checks))
    return bool(combined.item())


def run_with_fp32_fallback(
    fn: Callable[[PrecisionMode], T],
    precision: PrecisionMode,
    *,
    check_fn: Callable[[T], bool] | None = None,
    on_fallback: Callable[[PrecisionMode], None] | None = None,
) -> tuple[T, PrecisionMode]:
    """Execute `fn(precision)` and automatically retry in `'fp32'` if NaN/Inf occurs.

    Returns `(result, precision_used)`. When `precision == "fp32"`, runs once
    with no fallback retry.
    """
    result = fn(precision)
    if precision == "fp32":
        return result, "fp32"

    is_non_finite = check_fn(result) if check_fn is not None else has_non_finite(result)
    if not is_non_finite:
        return result, precision

    warnings.warn(
        f"Non-finite values (NaN/Inf) detected during {precision!r} execution; "
        "falling back to 'fp32'.",
        RuntimeWarning,
        stacklevel=2,
    )
    if on_fallback is not None:
        on_fallback(precision)

    fp32_result = fn("fp32")
    return fp32_result, "fp32"


def configure_cache_limit(profile: DeviceProfile | None = None) -> int | None:
    """Configure MLX's buffer cache limit for the detected hardware tier.

    Returns the configured cache limit in bytes on Metal or CUDA GPU, or `None`
    when running on CPU or if the backend does not support cache limits.
    """
    active_profile = profile if profile is not None else detect_device_profile()
    limit = active_profile.recommended_cache_limit_bytes
    if not active_profile.is_gpu or limit <= 0:
        return None
    try:
        mx.set_cache_limit(limit)
    except (RuntimeError, AttributeError, NotImplementedError):
        return None
    return limit


def maybe_clear_cache(
    profile: DeviceProfile | None = None,
    *,
    force: bool = False,
    threshold_ratio: float = _DEFAULT_CLEAR_THRESHOLD_RATIO,
) -> bool:
    """Conditionally clear the MLX GPU buffer cache at phase boundaries.

    Returns `True` if `mx.clear_cache()` was invoked, `False` otherwise.
    - Safely no-ops on CPU-only environments or unsupported backends.
    - When `force=True` on GPU, clears unconditionally (e.g., after unloading
      ESM-2 or slicing Pass-1 full-length tensors).
    - When `force=False`, skips clearing on 48+ GB GPUs and clears on 16–32 GB
      GPUs only when `active + cache > threshold_ratio * effective_working_set_bytes`.
    """
    if not (0.0 < threshold_ratio <= 1.0):
        raise ValueError(
            f"threshold_ratio must be in (0.0, 1.0], got {threshold_ratio!r}."
        )

    active_profile = profile if profile is not None else detect_device_profile()
    budget_bytes = active_profile.effective_working_set_bytes
    if not active_profile.is_gpu or budget_bytes <= 0:
        return False

    if not force:
        if active_profile.skip_inter_ligand_clear_cache:
            return False
        try:
            used_bytes = mx.get_active_memory() + mx.get_cache_memory()
        except (RuntimeError, AttributeError, NotImplementedError):
            return False
        threshold_bytes = int(threshold_ratio * budget_bytes)
        if used_bytes <= threshold_bytes:
            return False

    try:
        mx.clear_cache()
    except (RuntimeError, AttributeError, NotImplementedError):
        return False
    return True


class MemoryManager:
    """Phase-boundary MLX memory lifecycle controller per `plan.md` §4.2."""

    def __init__(
        self,
        profile: DeviceProfile | None = None,
        *,
        threshold_ratio: float = _DEFAULT_CLEAR_THRESHOLD_RATIO,
    ) -> None:
        if not (0.0 < threshold_ratio <= 1.0):
            raise ValueError(
                f"threshold_ratio must be in (0.0, 1.0], got {threshold_ratio!r}."
            )
        self._profile = profile if profile is not None else detect_device_profile()
        self._threshold_ratio = threshold_ratio
        self._cache_limit_bytes: int | None = None

    @property
    def profile(self) -> DeviceProfile:
        """Device profile managed by this controller."""
        return self._profile

    @property
    def threshold_ratio(self) -> float:
        """Working-set ratio triggering inter-ligand cache clearing."""
        return self._threshold_ratio

    @property
    def cache_limit_bytes(self) -> int | None:
        """Last applied MLX cache limit in bytes, or `None` if not configured/no-op."""
        return self._cache_limit_bytes

    def configure(self) -> int | None:
        """Apply the tier-appropriate MLX buffer cache limit."""
        self._cache_limit_bytes = configure_cache_limit(self._profile)
        return self._cache_limit_bytes

    def maybe_clear_cache(self, *, force: bool = False) -> bool:
        """Clear the MLX buffer cache if forced or above the working-set threshold."""
        return maybe_clear_cache(
            self._profile,
            force=force,
            threshold_ratio=self._threshold_ratio,
        )

    def on_esm_unloaded(self) -> bool:
        """Phase boundary (a): reclaim Python objects and Metal cache after unloading ESM-2."""
        gc.collect()
        return self.maybe_clear_cache(force=True)

    def on_post_crop(self) -> bool:
        """Phase boundary (b): release Pass-1 full-length buffers after pocket cropping."""
        if self._profile.skip_inter_ligand_clear_cache:
            return False
        return self.maybe_clear_cache(force=True)

    def on_between_ligands(self) -> bool:
        """Phase boundary (c): clear cache between ligands only if memory pressure exceeds 75%."""
        return self.maybe_clear_cache(force=False)

    def memory_snapshot(self) -> dict[str, int]:
        """Return current active, cached, and peak MLX memory usage in bytes."""
        if not self._profile.is_gpu:
            return {"active_bytes": 0, "cache_bytes": 0, "peak_bytes": 0}
        try:
            return {
                "active_bytes": int(mx.get_active_memory()),
                "cache_bytes": int(mx.get_cache_memory()),
                "peak_bytes": int(mx.get_peak_memory()),
            }
        except (RuntimeError, AttributeError, NotImplementedError):
            return {"active_bytes": 0, "cache_bytes": 0, "peak_bytes": 0}


__all__ = [
    "LINUX_BACKEND_INSTALL_HINT",
    "BackendKind",
    "BackendRequest",
    "DeviceKind",
    "DeviceProfile",
    "MemoryManager",
    "MemoryTier",
    "PrecisionMode",
    "PrecisionRequest",
    "configure_cache_limit",
    "detect_device_profile",
    "dtype_to_precision",
    "format_linux_missing_backend_error",
    "has_linux_mlx_backend",
    "has_non_finite",
    "is_cuda_available",
    "is_metal_backend",
    "maybe_clear_cache",
    "parse_cuda_compute_capability",
    "precision_to_dtype",
    "resolve_backend",
    "resolve_precision",
    "run_with_fp32_fallback",
]
