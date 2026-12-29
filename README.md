# FROIS · Fast Resolved Optical Image Simulation

FROIS renders point sources with optical PSFs and provides telescope and CCD simulation tools.
Install from the repository root with `python -m pip install .` and run
`python src/examples/batch_integrals.py` for a self-contained CPU/GPU example.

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

## Integration with the simulator

`TelescopeOptics.prepare_batch(method, shape, opts, dtype, **kwargs)` accepts
the fitted parameters used by the legacy simulator. Use
`optics.render_batch(renderer, obj, stamp)` with a Star or StarList to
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
