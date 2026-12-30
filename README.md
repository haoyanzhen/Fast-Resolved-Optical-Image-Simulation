# FROIS · Fast Resolved Optical Image Simulation

**3.1.0** · [Version history](CHANGELOG.md) · [中文使用手册](docs/manual.md) · [A100 evaluation](docs/cuda-validation.md)

FROIS renders point sources with optical PSFs and provides telescope and CCD simulation tools.
Install from the repository root with `python -m pip install .` and run
`python src/examples/batch_integrals.py` for a self-contained CPU/GPU example.

From the source checkout, run the examples with the installed package.
The first two commands use CPU PyTorch. The last two require an A100.

```sh
python src/examples/batch_integrals.py --device cpu
python src/examples/grouped_stamps.py
python src/examples/batch_integrals.py --backend cuda --method fft_2d
python src/examples/grouped_stamps.py --backend cuda
```

Use `--device cuda --backend torch` in the first example to run the reference
operators on GPU. Selecting a GPU alone keeps the PyTorch implementation.

## Pixel integrals

```python
import torch
from frois import GaussianPSF, prepare

psf = GaussianPSF([(1., 0., 0., 0.9, 0.8)])
render = prepare("fft_xy", psf, (16, 16))
stars = torch.tensor([[8.25, 8.1, 1000.]], dtype=torch.float32)
images = render(stars)
```

Rows contain local x, y and total flux. The lower pixel edges start at 0 and
centers at 0.5. Output is [star, y, x]. Finite stamps lose light outside the
window. Subtract the integer stamp origin **before** casting global coordinates
to float32. Both float32 and float64 inputs must match the prepared device
and dtype. Supply `out=` to reuse a destination tensor, including a host buffer.
This still allocates intermediate results.

GaussianPSF accepts any positive number of axis-aligned components, each
(weight, dx, dy, sigma_x, sigma_y). Weights are relative integrated fluxes.
Use `GaussianPSF.from_fit(rows)` for the project's peak amplitudes and 128.5-based
centers. MoffatPSF takes the FWHM for beta 2.5. SampledPSF takes a centered,
uniform 2-D density grid and positive half-width and half-height in pixels.
It normalizes by trapezoidal integration and interpolates bilinearly inside
the grid, with zero density outside.

| Method | PSFs | Parameters |
| --- | --- | --- |
| erf | Gaussian mixtures | Gaussian CDF differences |
| midpoint_xy, taylor_xy | Gaussian mixtures | subdivisions per axis, Taylor order 2 or 4 |
| midpoint_2d, fft_sampled | All three | subdivisions per axis |
| taylor_2d | Gaussian mixtures or Moffat | subdivisions, order 2 or Gaussian order 4 |
| fft_xy | Gaussian mixtures | analytic spectrum, optional bandwidth and period |
| fft_2d | Gaussian mixtures or Moffat | analytic spectrum, optional bandwidth and period |

In analytic FFTs the bandwidth spans both signs in cycles per pixel.
Period defaults to a padded square size derived from shape and PSF.
Inspect `render.grid` for (height period, width period, bandwidth).
Explicit values can introduce aliasing or wraparound. Validate them for your PSF.
The paper used period 26 and bandwidth 3 for its 16×16 A100 three-Gaussian case.
For large 2-D sampling grids, split the star list into memory-sized batches.

## Optional A100 backend

Install the package as usual on Linux with CUDA-enabled PyTorch. Set
`CUDA_HOME` to the toolkit directory or put `nvcc` on PATH. The first
CUDA preparation compiles the bundled source into the user's cache
(`$XDG_CACHE_HOME/frois` or `~/.cache/frois`). The default backend remains
`torch` on both CPU and GPU and needs no compiler.

```python
import torch
from frois import GaussianPSF, prepare

psf = GaussianPSF([(1., 0., 0., .9, .8)])
render = prepare("erf", psf, (16, 16), device="cuda", backend="cuda")
stars = torch.tensor([[8.25, 8.1, 1000.]], device="cuda", dtype=torch.float32)
images = render(stars)
```

For fitted peaks, use `TelescopeOptics(device="cuda")` and pass
`backend="cuda"` to its `prepare_batch` method. Use `render_batch` as usual.
The native backend accepts one to three axis-aligned Gaussian components,
16×16 or 32×32 stamps, and FP32 forward calls on compute capability 8.0.
Each call uses the current stream and returns an independent tensor unless
you pass `out=`. Unsupported requests raise an error.

| Method | CUDA settings |
|---|---|
| `erf` | Analytic edge differences |
| `midpoint_xy`, `midpoint_2d` | 128 subdivisions per axis by default, also supports 160 |
| `taylor_xy`, `taylor_2d` | 8 subdivisions, second order |
| `fft_xy`, `fft_2d` | Bandwidth 3, period equal to stamp side plus 24 |

For narrow profiles verify the grid against `erf`. The reference ellipse
requires `subdivisions=160` for both midpoint methods. See the
[A100 validation report](docs/cuda-validation.md).

## Integration with the simulator

`TelescopeOptics.prepare_batch(method, shape, opts, dtype, **kwargs)` accepts
the fitted parameters used by the legacy simulator. Use
`optics.render_batch(renderer, obj, stamp)` with a Star, StarList or StarBatch to
convert native magnitudes and return a Stamp. The legacy
`pixel_integrator_trible` also accepts the new method names. Its original
`fft` dispatch still uses sampled convolution. The legacy `fft_separable`,
`midpoint_separable` and `separable` aliases still mean midpoint averaging.
Use `fft_xy` for analytic two-axis FFT.

`PhaseArchive(render, grid, batch_size=1024)` builds unit-flux templates
in chunks. It selects the center of each phase cell and scales by flux.
Only fractional coordinates affect lookup. The caller places each image at
the corresponding integer location. Templates are centered on pixel
(width//2, height//2). Storage scales as grid² × height × width elements.
This approximate path is optional and independent of the direct-integral
accuracy target. The original Image_Archiver remains available.

## Validation

- [Paper code, input data and reproduction commands](papers/point_source/README.md)
- [Engineering tests and benchmarks](test/README.md)
- [Simulation manual](docs/manual.md)

Author: Hao Yan-Zhen. MIT license.
