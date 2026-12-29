# Point-source paper · code and evidence

This directory accompanies the v1.18 and v2.1 manuscripts. Its scripts are
separate from the installable package. Keep the directory layout intact.
The two manuscript labels are independent of the Python distribution version.

## Quick checks

Use Python 3.11 or newer with FROIS installed, NumPy, SciPy and Matplotlib.
From this directory choose **new** output directories for each job.

```sh
python prepare.py figures ./work/plots
python check_operators.py cpu
python compare_timing.py cpu --batch 128
python prepare.py 22 ./work/fft
(cd work/fft && python benchmark.py cpu torch point.json --cell fft_xy:128)
```

The first command verifies the archive manifest, regenerates Table 2 and
checks every row against the archived table. Figures 5, 7 and 8 are written
under work/plots/picture. No GPU or new timings are needed to draw them.
The next check compares 19 PSF/method pairs with independent references on
24 holdout stars per pair, then evaluates 1,054 records for each analytic FFT
at period 26. It checks both peak-normalized maximum pixel error and relative
in-window flux error at 1e-5. The extended test also compares the new and
archived FFT outputs directly. The timing check alternates two implementations,
with two warm-ups and five rounds of seven host-to-host calls each.
It is an engineering comparison, independent of the paper's selection rules.

## Sources and staging

Run `python prepare.py JOB DEST` here, then change into DEST before running
a driver. The staging utility copies the fitted PSF, dependencies, and the
job-specific configuration. On systems without sched_getaffinity, staged
legacy scripts omit CPU affinity metadata. Frozen files remain unchanged.

| Job | Evidence and typical entry |
| --- | --- |
| 10 | Older CPU and GPU baselines, benchmark.py and jax_paper10.py |
| 13 | Spatial methods and timing, python benchmark.py cpu torch cpu.json |
| 22 | v1.18 analytic FFT, benchmark.py and spectral.py |
| sizes | Figure 6, python sweep.py cpu torch sizes.json --method fft_xy |
| numeric | Matched sampled-PSF comparison, python run.py on CUDA |
| extensions | Pixel response and extended sources, python run_extensions.py cpu output |
| 25 | Phase lookup and amortization, python batch_curve.py output --batch 8192 on CUDA |
| 26 | JAX parameter search, sweep.py and accuracy26.py |
| 27 | v2.1 FFT selection and timing, python run.py torch or python run.py jax |
| 28 | Peak memory and profiling, python measure.py torch memory or python measure.py jax memory 16384 |

- v1.18/evidence/timing/reference contains the spatial methods and discrete
  convolution. Its kernels.py maps midpoint_xy to the historical
  fft_separable name. Its own fft_xy is a sampled convolution.
- v1.18/evidence/timing/main/spectral.py builds the analytic spectra on each
  batch. v2.1/evidence/entries/PAPER27/spectral.py adds the explicit period.
  Both fft_xy and fft_2d use this file for the analytical paper comparison.
  The production API calls the total frequency span bandwidth. Its value
  3 corresponds to the archived spectral argument subdivisions=3.
- v2.1/evidence/entries/PAPER27/run.py and jax_render.py implement the updated
  A100 comparison. At 16×16 the selected FFT period is 26 and the JAX-GalSim
  transform is 54×54 with two subpixels per axis. Figure 6 retains its own
  settings (32 and 128×128 for the 16×16 case). Only three A100 paths changed.
- v2.1/evidence/table2.py and selection.py combine retained results with
  timing.csv and summary.csv. The three updated times use the lowest median
  among the three retested batches. Figure 7 uses minimum per-star peak
  memory, which can occur at a different batch. See [accuracy notes](v2.1/补充说明.md)
  in the v2.1 directory.
- support contains supplementary drivers, the separate PAPER28 plan and
  machine-readable outcomes. SHA256SUMS covers the archived inputs and code.
  ORIGINAL_SHA256 records original checksums for files whose workstation
  paths or NVTX loader paths were made relative. Preserve CSV line endings.
  The fitted NumPy input is in v1.18/evidence/timing/main.

## Accelerator environment

The main updated experiment used an NVIDIA A100 with PyTorch 2.13.0+cu132.
The external baseline used JAX 0.12.1 and JAX-GalSim 2026.7.0 with GalSim,
jaxlib and the CUDA 12 plugin in a separate environment. The historical
drivers check package metadata, GPU availability, sample hashes and/or
compiled grids. Use one visible idle GPU with enough memory, set
XLA_PYTHON_CLIENT_PREALLOCATE=false and limit BLAS and OpenMP to one thread.
For an engineering GPU check use `python check_operators.py cuda` and
`python compare_timing.py cuda --batch 16384`.

Profiling requires Nsight Systems and NVTX headers. In the staged directory
build the marker with `cc -shared -fPIC -I"$CUDA_HOME/include" nvtx.c -o libpaper10nvtx.so`.
For example, run `nsys profile --trace=cuda,nvtx --sample=none -o traces/torch python measure.py torch profile`
in job 28. Keep each rerun in a fresh location. Hardware-specific traces,
server scheduler scripts and every historical exploratory run are outside this
archive. Archived analysis helpers that inspect original server run trees
require those trees. Timing values vary across hardware and software versions.
