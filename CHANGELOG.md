# FROIS version history

| Major series | Main contribution |
|---|---|
| 0.x | Implemented the basic point-source simulation and pixel integration operators. |
| 1.x | Added fine-grained accuracy and timing measurements, two-axis algorithms and initial performance optimizations. |
| 2.x | Measured the best observed performance of the reference operators under common accuracy criteria. The [paper tables](papers/point_source/v2.1/evidence/table2.csv) record the hardware-specific results. |
| 3.x | Implemented dedicated CUDA kernels and integrated them into the prepared renderer and telescope simulator. |

## 3.1.1

- Reuse shared host output buffers and rotate method order in the A100 benchmark. Report pageable and pinned timings separately for both backends.
- Document how GPU-to-host transfer time affected the Taylor comparison and include the [updated measurements](docs/cuda-validation.md). Rendering code and defaults are unchanged from 3.1.0.

## 3.1.0

- Select the optional A100 backend with `backend="cuda"` for seven Gaussian integrators. The PyTorch backend remains the default.
- Package the CUDA source with the runtime, compiling on first use. Support FP32 forward rendering for 16×16 and 32×32 stamps with one to three axis-aligned components.
- Run the [single-Gaussian](src/examples/batch_integrals.py) and [grouped telescope](src/examples/grouped_stamps.py) examples. See the [validation and timing report](docs/cuda-validation.md).

## 2.1.0

### Optical rendering

- Prepare an independent renderer with `frois.prepare`. Local input rows contain x, y and total flux. Output tensors are ordered by source, y, x.
- Choose between midpoint, Taylor, erf, sampled FFT and analytic FFT methods. The analytic FFTs expose frequency bandwidth and period independently. Keep the automatic settings unless a smaller grid has been validated for the intended PSF and stamp.
- Render axis-aligned Gaussian mixtures, circular Moffat profiles with beta 2.5 and uniform sampled optical PSFs. See the [method table](README.md#pixel-integrals) for supported combinations.
- Build optional nearest-cell templates in chunks with `PhaseArchive`. This approximation has its own phase-quantization error.

### Compatibility

- Existing `TelescopeOptics` methods remain available. `fft_separable` still denotes the historical midpoint average. Use `fft_xy` for analytic two-axis FFT and `fft_2d` for analytic 2-D FFT.
- The prepared optics adapter preserves both image and source dimensions of a StarBatch. Subtract the stamp origin before converting positions to single precision. Information already lost in global float32 coordinates cannot be recovered by moving the origin later.
- Fix rectangular stamp geometry, offset handling, cancellation in the Taylor integral and single-source or list composition on the CCD. Previously affected simulations may change.
- The standalone renderer can be imported without loading HDF5, FITS or CSV readers. The standard installation includes the full simulator dependencies. Install the plots extra for illustration tools. Importing FROIS no longer overrides OpenMP runtime settings.
- The distribution and `frois.__version__` now report the same version.

### Reproduction

The [paper archive](papers/point_source/README.md) is part of the repository source snapshot. Use that snapshot for benchmarks, the fitted PSF and figure scripts. The Python wheel contains the runtime. Manuscript versions v1.18 and v2.1 identify evidence sets, independently of software versions. External GalSim and JAX-GalSim baselines remain separate from FROIS.
