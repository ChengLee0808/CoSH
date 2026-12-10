"""Retained-region convolution using the original 4x Fresnel kernel.

For same-size input/output n, only lags -(n-1)..n-1 contribute.
Embedding these at lag % m is unambiguous for m >= 2*n-1.
This is exact for the retained ROI, not for the discarded exterior.
The separable construction applies to the current Fresnel approximation,
not to a square-root angular-spectrum transfer function.
"""
from functools import lru_cache
from pathlib import Path
import sys
import os
import time
import numpy as np
from scipy import fft

_local = Path(__file__).with_name('.gpu_packages')
if _local.exists():
    sys.path.append(str(_local))
    _runtime = _local / 'nvidia' / 'cuda_runtime'
    if (_runtime / 'include' / 'cuda_runtime.h').exists():
        os.environ.setdefault('CUDA_PATH', str(_runtime))
    if os.name == 'nt':
        os.environ['PATH'] = os.pathsep.join(str(p) for p in (_local / 'nvidia').glob('*/bin')) + os.pathsep + os.environ.get('PATH', '')
        _dll_handles = [os.add_dll_directory(str(p))
                        for p in (_local / 'nvidia').glob('*/bin')]
os.environ.setdefault('CUPY_CACHE_DIR', str(Path(__file__).with_name('.cupy_cache')))
try:
    import cupy as cp
    GPU_AVAILABLE = cp.cuda.runtime.getDeviceCount() > 0
except (ImportError, RuntimeError):
    cp = None
    GPU_AVAILABLE = False


def candidates(shape):
    minimum = 2 * max(shape) - 1
    choices = {fft.next_fast_len(minimum), 2048, 2160, 2304,
               2400, 2420, 2430, 2500, 2560, 2592, 2700}
    return sorted(m for m in choices if minimum <= m <= max(2700, fft.next_fast_len(minimum)))


class FresnelROI:
    def __init__(self, shape, wavelength, distance, pixel_size, size, gpu=False):
        self.shape = tuple(shape)
        if size < 2 * max(shape) - 1:
            raise ValueError('FFT size must be >= 2*max(input_shape)-1')
        self.size = size
        self.xp = cp if gpu else np
        self.fft = cp.fft if gpu else fft
        axes = []
        for n in shape:
            # H is separable: two 1-D IFFTs exactly reconstruct its spatial kernel.
            freq = np.fft.fftfreq(4 * n, d=pixel_size)
            h = np.fft.ifft(np.exp(-1j * np.pi * wavelength * distance * freq**2))
            lags = np.arange(-(n - 1), n)
            embedded = np.zeros(size, dtype=np.complex128)
            embedded[lags % size] = h[lags % (4 * n)]
            axes.append(np.fft.fft(embedded))
        transfer = np.exp(2j * np.pi * distance / wavelength) * axes[0][:, None] * axes[1][None, :]
        self.transfer = self.xp.asarray(transfer.astype(np.complex64))
        self.buffer = self.xp.zeros((size, size), dtype=self.xp.complex64)

    def field(self, field):
        ny, nx = self.shape
        if field.shape != self.shape:
            raise ValueError('Input shape differs from the configured ROI')
        self.buffer.fill(0)
        self.buffer[:ny, :nx] = self.xp.asarray(field, dtype=self.xp.complex64)
        spectrum = self.fft.fft2(self.buffer)
        spectrum *= self.transfer
        return self.fft.ifft2(spectrum)[:ny, :nx]

    def intensity(self, field):
        out = self.xp.abs(self.field(field))**2
        out /= self.xp.maximum(out.max(), self.xp.finfo(self.xp.float32).tiny)
        return cp.asnumpy(out) if self.xp is cp else out


def benchmark(plan, field, repeats=15):
    """Warm end-to-end propagation, including CPU/GPU transfers."""
    for _ in range(3):
        plan.intensity(field)
    samples = []
    for _ in range(repeats):
        if plan.xp is cp:
            cp.cuda.get_current_stream().synchronize()
        start = time.perf_counter()
        plan.intensity(field)
        if plan.xp is cp:
            cp.cuda.get_current_stream().synchronize()
        samples.append((time.perf_counter() - start) * 1000)
    return float(np.median(samples))


@lru_cache(maxsize=2)
def get_plan(shape, wavelength, distance, pixel_size):
    if not GPU_AVAILABLE:
        return FresnelROI(shape, wavelength, distance, pixel_size, candidates(shape)[0])
    probe = np.ones(shape, dtype=np.complex64)
    timings = []
    for size in candidates(shape):
        plan = FresnelROI(shape, wavelength, distance, pixel_size, size, gpu=True)
        elapsed = benchmark(plan, probe)
        timings.append((elapsed, size))
        print(f'GPU FFT {size}x{size}: {elapsed:.3f} ms')
        del plan
        cp.fft.config.get_plan_cache().clear()
        cp.get_default_memory_pool().free_all_blocks()
    elapsed, size = min(timings)
    print(f'Selected GPU FFT {size}x{size} ({elapsed:.3f} ms)')
    return FresnelROI(shape, wavelength, distance, pixel_size, size, gpu=True)


def propagate_roi(field, wavelength, distance, pixel_size):
    return get_plan(tuple(field.shape), wavelength, distance, pixel_size).intensity(field)
