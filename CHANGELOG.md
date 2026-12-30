# FROIS 2.2.0.dev0

- Add an optional CUDA backend for seven forward Gaussian integrators on A100. The default PyTorch backend and its grid settings are unchanged.
- Include the CUDA source in the wheel and compile on first use. See the [validation report](docs/cuda-validation.md).

# FROIS 2.1.0

## Optical rendering

- Prepare an independent renderer with `frois.prepare`. Local input rows contain x, y and total flux. Output tensors are ordered by source, y, x.
- Choose between midpoint, Taylor, erf, sampled FFT and analytic FFT methods. The analytic FFTs expose frequency bandwidth and period independently. Keep the automatic settings unless a smaller grid has been validated for the intended PSF and stamp.
- Render axis-aligned Gaussian mixtures, circular Moffat profiles with beta 2.5 and uniform sampled optical PSFs. See the [method table](README.md#pixel-integrals) for supported combinations.
- Build optional nearest-cell templates in chunks with `PhaseArchive`. This approximation has its own phase-quantization error.

## Compatibility

- Existing `TelescopeOptics` methods remain available. `fft_separable` still denotes the historical midpoint average. Use `fft_xy` for analytic two-axis FFT and `fft_2d` for analytic 2-D FFT.
- The prepared optics adapter preserves both image and source dimensions of a StarBatch. Subtract the stamp origin before converting positions to single precision. Information already lost in global float32 coordinates cannot be recovered by moving the origin later.
- Fix rectangular stamp geometry, offset handling, cancellation in the Taylor integral and single-source or list composition on the CCD. Previously affected simulations may change.
- The standalone renderer can be imported without loading HDF5, FITS or CSV readers. The standard installation includes the full simulator dependencies. Install the plots extra for illustration tools. Importing FROIS no longer overrides OpenMP runtime settings.
- The distribution and `frois.__version__` now report the same version.

## Reproduction

The [paper archive](papers/point_source/README.md) is part of the repository source snapshot. Use that snapshot for benchmarks, the fitted PSF and figure scripts. The Python wheel contains the runtime. Manuscript versions v1.18 and v2.1 identify evidence sets, independently of software versions. External GalSim and JAX-GalSim baselines remain separate from FROIS.
