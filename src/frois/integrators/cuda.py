"""Optional sm_80 backend. Build once per source and toolkit, outside the wheel."""
import ctypes
from functools import lru_cache
import hashlib
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import torch

from .psf import GaussianPSF


@lru_cache(maxsize=1)
def _library():
    home = os.getenv("CUDA_HOME") or os.getenv("CUDA_PATH")
    nvcc = (str(Path(home) / "bin/nvcc") if home else
            shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc")
    if not nvcc or not Path(nvcc).is_file():
        raise RuntimeError("Set CUDA_HOME to a CUDA toolkit containing bin/nvcc")
    src = Path(__file__).with_name("gaussian.cu")
    key = hashlib.sha256(src.read_bytes() + subprocess.check_output([nvcc, "--version"])).hexdigest()
    root = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache") / "frois" / key
    root.mkdir(parents=True, exist_ok=True)
    so = root / "gaussian.so"
    if not so.exists():
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            path = Path(tmp) / so.name
            subprocess.run([nvcc, "-O3", "-arch=sm_80", "-std=c++17", "-Xcompiler=-fPIC",
                            "--shared", str(src), "-o", str(path)], check=True)
            os.replace(path, so)
    fn = ctypes.CDLL(str(so)).render
    fn.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 5
    fn.restype = ctypes.c_int
    return fn


def prepare_cuda(method, psf, shape, device, dtype, subdivisions, order, bandwidth, period):
    modes = dict(erf=0, taylor_xy=1, midpoint_xy=2, taylor_2d=3, midpoint_2d=4,
                 fft_xy=5, fft_2d=6)
    if method not in modes or not isinstance(psf, GaussianPSF) or len(psf.components) > 3:
        raise ValueError("CUDA requires a supported method and 1–3 Gaussian components")
    n = shape[0]
    if shape not in ((16, 16), (32, 32)) or dtype != torch.float32:
        raise ValueError("CUDA requires FP32 and square stamps of side 16 or 32")
    mode = modes[method]
    spectral = mode in (5, 6)
    length = n + 24
    if spectral:
        if subdivisions is not None or bandwidth not in (None, 3) or period not in (None, length):
            raise ValueError("CUDA FFT uses bandwidth=3 and period=side+24")
    elif bandwidth is not None or period is not None:
        raise ValueError("FFT parameters require an FFT method")
    if mode == 0 and subdivisions is not None:
        raise ValueError("erf has no subpixel grid")
    if mode in (1, 3) and (order != 2 or subdivisions not in (None, 8)):
        raise ValueError("CUDA Taylor requires order=2 and subdivisions=8")
    if mode in (2, 4):
        if subdivisions not in (None, 128, 160):
            raise ValueError("CUDA midpoint supports 128 or 160 subdivisions")
        if subdivisions == 160:
            mode = 9 if mode == 2 else 10
    if device.type != "cuda":
        raise ValueError("backend='cuda' requires an available CUDA device")
    target = device
    if torch.cuda.get_device_capability(target) != (8, 0):
        raise ValueError("CUDA Gaussian kernels require compute capability 8.0")

    params = np.tile([0., 0., 0., 1., 1.], (3, 1)).astype(np.float32)
    for i, (w, dx, dy, sx, sy) in enumerate(psf.components):
        amplitude = w / 4 if mode == 0 else w / (2 * math.pi * sx * sy)
        if mode in (0, 1, 2, 3, 9):
            sx, sy = 1 / sx, 1 / sy
        params[i] = amplitude, dx, dy, sx, sy
    if not np.isfinite(params).all() or np.any(params[:, 3:] <= 0):
        raise ValueError("Invalid FP32 Gaussian parameters")
    launch = _library()

    def render(stars):
        b = len(stars)
        if stars.requires_grad or b >= 2**31 or stars.layout != torch.strided:
            raise ValueError("CUDA supports dense forward-only batches smaller than 2^31")
        with torch.cuda.device(target):
            stream = torch.cuda.current_stream(target)
            x = torch.resolve_neg(stars).contiguous()
            x.record_stream(stream)
            out = x.new_empty((b, n, n))
            buf = None
            if spectral:
                dims = (b, 6, length) if mode == 5 else ((b + 1) // 2, length, length)
                buf = torch.empty(dims, dtype=torch.complex64, device=target)

            def call(stage):
                code = launch(stage, n, b, x.data_ptr(), params.ctypes.data, out.data_ptr(),
                              buf.data_ptr() if spectral else None, stream.cuda_stream)
                if code:
                    raise RuntimeError(f"CUDA Gaussian launch failed with code {code}")

            call(mode)
            if spectral:
                inverse = torch.fft.ifft if mode == 5 else torch.fft.ifft2
                inverse(buf, norm="forward", out=buf)
                call(mode + 2)
            return out

    render.grid = (length, length, 3) if spectral else None
    return render
