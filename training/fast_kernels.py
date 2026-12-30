"""Runtime-compiled, stream-aware HIP/CUDA operators for the hex tower."""

import copy
import ctypes as ct
import hashlib
import os
import sys
from ctypes.util import find_library
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import harmonies_py as hp
import numpy as np
import torch
from torch import Tensor


def _library(name, *roots):
    pattern = f"{name}*.dll" if os.name == "nt" else f"lib{name}.so*"
    for root in (*roots, Path(torch.__file__).parent / "lib"):
        for path in sorted(root.glob(pattern)):
            if "builtins" not in path.name and ".alt." not in path.name:
                return ct.CDLL(str(path))
    return ct.CDLL(find_library(name) or name)


def _check(fn, *args):
    code = fn(*args)
    if code:
        raise RuntimeError(f"{fn.__name__} failed ({code})")


class _HipRtcBackend:
    compiler = "hiprtc"
    module = "hipModule"
    image = "Code"
    launch = "hipModuleLaunchKernel"

    def __init__(self, device):
        try:
            import _rocm_sdk_core
            root = Path(_rocm_sdk_core.__file__).parent
        except ImportError:
            root = Path(os.getenv("ROCM_PATH", "/opt/rocm"))
        roots = (root / "bin", root / "lib")
        self.rtc = _library("hiprtc", *roots)
        self.driver = _library("amdhip64", *roots)
        self.arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
        self.flags = [f"--offload-arch={self.arch}", "-O3", f"-I{root / 'include'}"]


class _NvRtcBackend:
    compiler = "nvrtc"
    module = "cuModule"
    image = "PTX"
    launch = "cuLaunchKernel"

    def __init__(self, device):
        base = Path(torch.__file__).parent.parent / "nvidia"
        roots = [
            base / pkg / folder
            for pkg in ("cuda_nvrtc", "cu13", "cu12")
            for folder in ("lib", "bin")
        ]
        if os.name != "nt":
            roots.extend([
                Path("/usr/local/cuda/lib64"),
                Path("/usr/local/cuda/targets/x86_64-linux/lib"),
            ])
        self.rtc = _library("nvrtc", *roots)
        if os.name == "nt":
            # NVRTC uses LoadLibrary internally and cannot see Python DLL directories.
            root = Path(self.rtc._name).parent
            if root.is_absolute():
                for path in root.glob("nvrtc-builtins64_*.dll"):
                    self.builtins = ct.CDLL(str(path))
                    break
        self.driver = ct.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
        major, minor = torch.cuda.get_device_capability(device)
        self.arch = f"compute_{major}{minor}"
        self.flags = [f"--gpu-architecture={self.arch}"]


def _compile(backend, dtype):
    def rtc(name):
        return getattr(backend.rtc, backend.compiler + name)

    source = Path(__file__).with_name("hex_kernels.cu").read_bytes()
    options = [flag.encode() for flag in backend.flags]
    if dtype == torch.bfloat16:
        options.append(b"-DBF16")
    major, minor = ct.c_int(), ct.c_int()
    _check(rtc("Version"), ct.byref(major), ct.byref(minor))
    key = hashlib.sha256(source + repr((major.value, minor.value, options)).encode()).hexdigest()
    cache = Path.home() / ".cache" / "harmonies_kernels"
    path = cache / f"{backend.arch}_{key[:16]}.bin"
    if path.is_file():
        return path.read_bytes()
    prog = ct.c_void_p()
    _check(rtc("CreateProgram"), ct.byref(prog), source, b"hex.cu", 0, None, None)
    try:
        flags = (ct.c_char_p * len(options))(*options)
        status = rtc("CompileProgram")(prog, len(options), flags)
        name = "ProgramLog" if status else backend.image
        size = ct.c_size_t()
        _check(rtc("Get" + name + "Size"), prog, ct.byref(size))
        data = ct.create_string_buffer(size.value)
        _check(rtc("Get" + name), prog, data)
        if status:
            raise RuntimeError(data.value.decode(errors="replace"))
    finally:
        _check(rtc("DestroyProgram"), ct.byref(prog))
    cache.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=cache, delete=False) as tmp:
        tmp.write(data.raw)
    os.replace(tmp.name, path)
    return data.raw


class _Kernels:
    def __init__(self, device, dtype):
        torch.cuda.init()
        torch.zeros(1, device=device)
        self.device = device
        backend = (_HipRtcBackend if torch.version.hip else _NvRtcBackend)(device)
        image = _compile(backend, dtype)
        module = ct.c_void_p()
        _check(getattr(backend.driver, backend.module + "LoadData"), ct.byref(module), image)
        self.launch = getattr(backend.driver, backend.launch)
        self.functions = {}
        for stem in ("hex_pre_pw1", "add_bcast_silu"):
            for suffix in ("_fwd", "_bwd"):
                name = stem + suffix
                fn = ct.c_void_p()
                _check(getattr(backend.driver, backend.module + "GetFunction"),
                       ct.byref(fn), module, name.encode())
                self.functions[name] = fn
        nb = hp.neighbors_table()
        rev = np.full((4, 26, 6), 26, dtype=np.uint8)
        for s, h, k in zip(*np.nonzero(nb >= 0)):
            j = nb[s, h, k]
            if rev[s, j, k] != 26:
                raise ValueError("reverse neighbors must be unique per direction")
            rev[s, j, k] = h
        self.nb = torch.as_tensor(np.where(nb < 0, 26, nb), device=device, dtype=torch.uint8)
        self.rev = torch.as_tensor(rev, device=device)
        self.counts = torch.tensor(hp.hex_counts(), device=device, dtype=torch.uint8)

    def run(self, name, grid, width, shared, *args):
        values = [ct.c_void_p(a.data_ptr()) if isinstance(a, Tensor) else
                  ct.c_float(a) if isinstance(a, float) else ct.c_int(a) for a in args]
        argv = (ct.c_void_p * len(values))(*(ct.addressof(a) for a in values))
        stream = ct.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        _check(self.launch, self.functions[name], grid, 1, 1, width, 1, 1, shared, stream, argv, None)


@lru_cache(None)
def kernels(device, dtype):
    with torch.cuda.device(device):
        return _Kernels(device, dtype)


def _validate(x, *fields):
    if not x.is_cuda or x.dtype not in (torch.float16, torch.bfloat16) or not x.is_contiguous():
        raise ValueError("expected contiguous GPU FP16/BF16 input")
    if x.ndim != 3 or not x.numel() or x.shape[-1] > 1024:
        raise ValueError("invalid kernel dimensions")
    for t, shape, dtype in fields:
        if (t.device != x.device or t.dtype != dtype or t.shape != shape or not t.is_contiguous()):
            raise ValueError(f"invalid kernel argument, expected contiguous {shape} {dtype}")


def _hex_inputs(x, w, bias, dw, side):
    b, h, d = x.shape
    if h != 26 or d not in (96, 128, 192):
        raise ValueError("unsupported hex shape")
    _validate(x, (w, (d,), x.dtype), (bias, (d,), x.dtype), (dw, (7, d), x.dtype),
              (side, (b,), torch.uint8))


def _hex_outputs(x, w, bias, dw, side):
    b, h, d = x.shape
    dtype = torch.float32 if x.dtype == torch.bfloat16 else x.dtype
    return (x.new_empty(b, h, 3*d, dtype=dtype), x.new_empty(b, 2*d, dtype=dtype),
            x.new_empty(b, h, dtype=torch.float32), x.new_empty(b, h, dtype=torch.float32),
            x.new_empty(b, d, dtype=torch.uint8))


@torch.library.custom_op("harmonies::hex_pre_pw1", mutates_args=())
def hex_pre_pw1(x: Tensor, w: Tensor, bias: Tensor, dw: Tensor, side: Tensor
                ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    _hex_inputs(x, w, bias, dw, side)
    b, h, d = x.shape
    outputs = _hex_outputs(x, w, bias, dw, side)
    with torch.cuda.device(x.device):
        k = kernels(x.device, x.dtype)
        k.run("hex_pre_pw1_fwd", b, d, h*d*4, x, w, bias, dw, side, k.nb, k.counts,
              *outputs, b, d, 1e-5)
    return outputs


hex_pre_pw1.register_fake(_hex_outputs)


@torch.library.custom_op("harmonies::hex_pre_pw1_bwd", mutates_args=())
def _hex_bwd(dc: Tensor, dg: Tensor, x: Tensor, w: Tensor, bias: Tensor, dw: Tensor,
             side: Tensor, mean: Tensor, rstd: Tensor, argmax: Tensor
             ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    _hex_inputs(x, w, bias, dw, side)
    b, h, d = x.shape
    _validate(x, (dc, (b,h,3*d), x.dtype), (dg, (b,2*d), x.dtype),
              (mean, (b,h), torch.float32), (rstd, (b,h), torch.float32),
              (argmax, (b,d), torch.uint8))
    grid = min(b, 240)
    dx = torch.empty_like(x)
    partial = x.new_empty(grid, 9, d, dtype=torch.float32)
    with torch.cuda.device(x.device):
        k = kernels(x.device, x.dtype)
        k.run("hex_pre_pw1_bwd", grid, d, 6*h*d, dc, dg, x, w, bias, dw, mean, rstd,
              argmax, side, k.nb, k.rev, k.counts, dx, partial, b, d)
    grad = partial.sum(0)
    return dx, grad[0].to(x.dtype), grad[1].to(x.dtype), grad[2:].to(x.dtype)


@_hex_bwd.register_fake
def _fake_hex_bwd(dc, dg, x, w, bias, dw, side, mean, rstd, argmax):
    return tuple(torch.empty_like(t) for t in (x, w, bias, dw))


def _save_hex(ctx, inputs, output):
    ctx.mark_non_differentiable(*output[2:])
    ctx.save_for_backward(*inputs, *output[2:])


def _backward_hex(ctx, dc, dg, *_):
    dtype = ctx.saved_tensors[0].dtype
    return (*_hex_bwd(dc.to(dtype).contiguous(), dg.to(dtype).contiguous(), *ctx.saved_tensors), None)


hex_pre_pw1.register_autograd(_backward_hex, setup_context=_save_hex)


@torch.library.custom_op("harmonies::add_bcast_silu", mutates_args=())
def add_bcast_silu(x: Tensor, v: Tensor) -> Tensor:
    b, n, d = x.shape
    _validate(x, (v, (b,d), torch.float32))
    out = torch.empty_like(x)
    with torch.cuda.device(x.device):
        kernels(x.device, x.dtype).run("add_bcast_silu_fwd", b, d, 0, x, v, out, b, n, d)
    return out


@add_bcast_silu.register_fake
def _fake_silu(x, v):
    return torch.empty_like(x)


@torch.library.custom_op("harmonies::add_bcast_silu_bwd", mutates_args=())
def _silu_bwd(dy: Tensor, x: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
    b, n, d = x.shape
    _validate(x, (v, (b,d), torch.float32), (dy, x.shape, x.dtype))
    dx, dv = torch.empty_like(x), torch.empty_like(v)
    with torch.cuda.device(x.device):
        kernels(x.device, x.dtype).run("add_bcast_silu_bwd", b, d, 0, dy, x, v, dx, dv, b, n, d)
    return dx, dv


@_silu_bwd.register_fake
def _fake_silu_bwd(dy, x, v):
    return torch.empty_like(x), torch.empty_like(v)


def _save_silu(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _backward_silu(ctx, dy):
    return _silu_bwd(dy.contiguous(), *ctx.saved_tensors)


add_bcast_silu.register_autograd(_backward_silu, setup_context=_save_silu)


def native_copy(model, dtype):
    result = copy.deepcopy(model).to(dtype=dtype)
    result.use_fast_kernels = True
    return result


class O2MasterOptimizer:
    """Keep the original FP32 model and optimizer authoritative across save and resume."""

    def __init__(self, master, optimizer, scaler, dtype):
        self.master = master
        self.optimizer = optimizer
        self.scaler = scaler
        self.model = native_copy(master, dtype)
        self.done = None
        self.params = list(master.parameters())
        self.low = list(self.model.parameters())
        self.buffers = [torch.zeros_like(p) for p in self.params]

    @torch.no_grad()
    def copy_grads(self):
        dst, src = [], []
        for p, q, buf in zip(self.params, self.low, self.buffers):
            if q.grad is None:
                p.grad = None
            else:
                p.grad = buf
                dst.append(buf)
                src.append(q.grad)
        torch._foreach_copy_(dst, src)

    def step(self, loss, max_grad_norm):
        self.model.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.copy_grads()
        # GradScaler checks and unscales the FP32 buffers via
        # torch._amp_foreach_non_finite_check_and_unscale_ before clipping.
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.params, max_grad_norm)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        with torch.no_grad():
            torch._foreach_copy_(self.low, self.params)
        if sys.platform == "win32":
            # Bound queued work to the current step while overlapping host submission.
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(self.params[0].device))
            if self.done is not None:
                self.done.synchronize()
            self.done = event
