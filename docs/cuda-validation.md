# A100 Gaussian integration validation

FROIS 3.1.1 updates the benchmark and report. The rendering code is unchanged.
The measurements below were collected with the 3.1.0 wheel.

FROIS 3.1.0, Linux, NVIDIA A100 80 GB PCIe, CUDA Toolkit 13.2,
PyTorch 2.13.0+cu132. The Python wheel includes Gaussian CUDA source.
The test process imported the unpacked wheel and compiled the source on first use.

## Acceptance

Both examples ran on CPU and A100. Local CPU regression ran 12 tests successfully and skipped the three native cases.
All 12 engineering tests passed on A100. Coverage includes existing CPU
operators, forward calls on a non-default stream, non-contiguous inputs,
odd and even batches, empty batches, grouped StarBatch photometry, host
output reuse, and rejection of unsupported requests. Both input orders of
the paired FFT were checked against FP64 because reordering changes pairings.
Use `python -m unittest test.test_integrators test.test_cuda` from the checkout.
The three native tests skip on systems without an sm_80 device.

The accuracy suite compares FP32 16×16 stamps against FP64 edge integrals.
Each image must pass both limits of 1e-5. Pixel error is the largest absolute
pixel residual divided by the reference peak. Flux error is the absolute
sum of residuals divided by the reference flux inside the stamp.
The fitted mixture uses the 1,054 PAPER27 cases including edge and corner
positions. The ellipse uses the first 39 cases, geometric mean FWHM 1.5
pixels and sigma_y/sigma_x of 1.8. Midpoint uses 128 and 160 subdivisions
respectively. Results cover these profiles and grids only.

| Method | Mixture pixel | Mixture flux | Ellipse pixel | Ellipse flux |
|---|---:|---:|---:|---:|
| erf | 2.83e-7 | 2.18e-7 | 5.35e-7 | 2.64e-7 |
| Taylor XY | 2.24e-6 | 5.55e-7 | 5.55e-6 | 1.89e-6 |
| Midpoint XY | 6.99e-6 | 2.10e-6 | 7.50e-6 | 3.07e-6 |
| FFT XY | 1.04e-6 | 1.17e-6 | 2.71e-6 | 1.34e-6 |
| Taylor 2D | 2.24e-6 | 5.85e-7 | 5.45e-6 | 1.87e-6 |
| Midpoint 2D | 6.82e-6 | 2.09e-6 | 6.92e-6 | 3.07e-6 |
| FFT 2D | 1.14e-6 | 1.29e-6 | 2.71e-6 | 1.36e-6 |

All 7,651 method/image combinations passed. The full reference inputs
are external. Run `python test/check_cuda_accuracy.py FIT.npy reference.npz`
using the project fit and CUDA01 run 20261230T114301Z_full.
The script checks the input hashes and writes JSON to standard output.

## 3.1.0 package performance

On 31 December 2026 we retested both backends with **shared host output
buffers** on the same idle A100. Each time is in µs/star and includes input
upload, rendering and a blocking return to the CPU. Speedup divides PyTorch
time by native CUDA time **within the same memory type and batch size**.

| Method | Stars | Pageable PyTorch | Pageable CUDA | Speedup | Pinned PyTorch | Pinned CUDA | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| erf | 16384 | 0.13860 | 0.11129 | 1.25× | 0.07737 | 0.05039 | 1.54× |
| taylor_xy | 16384 | 0.19290 | 0.11195 | 1.72× | 0.13213 | 0.05094 | 2.59× |
| midpoint_xy | 16384 | 0.49476 | 0.11696 | 4.23× | 0.43432 | 0.05640 | 7.70× |
| fft_xy | 16384 | 0.17171 | 0.11992 | 1.43× | 0.11109 | 0.05926 | 1.87× |
| taylor_2d | 16384 | 2.34373 | 0.12600 | 18.60× | 2.28376 | 0.06537 | 34.94× |
| midpoint_2d | 256 | 253.90093 | 2.12173 | 119.67× | 253.68155 | 2.00339 | 126.63× |
| fft_2d | 16384 | 0.41844 | 0.13742 | 3.05× | 0.35802 | 0.07659 | 4.67× |

The dense PyTorch 2-D midpoint reference uses 256 stars to fit its working
set. At 16,384 stars native 2-D midpoint also ran in **1.77804 µs/star**
with pageable output and **1.71813 µs/star** with pinned output. No PyTorch
time was measured for that larger grid.

### Why the Taylor ranking changed

The [earlier run](cuda-3.1.0.jsonl) allocated a separate host output for
each method. It measured 0.11155 µs/star for two-axis Taylor and 0.08326
for 2-D Taylor. In a [separate Nsight trace](cuda-3.1.0-transfer.csv)
with that allocation pattern, the median GPU-to-host copy took 0.09332
versus 0.05688 µs/star. That gap exceeded the kernel time saved by two-axis
Taylor (0.00199 versus 0.01627 µs/star). The exact cause of the copy-speed
variation remains unresolved. With shared destinations, two-axis Taylor
was faster in both memory configurations.

For a 16 MiB output (16,384 stars), a separate blocking copy of an
already rendered image took 0.10434 µs/star into pageable memory and
0.04459 into pinned memory. This diagnostic includes host overhead.
Pinning the destination is optional. Allocate it once outside the batch loop.

```python
# render is a prepared CUDA renderer for 16×16 stamps.
out = torch.empty((batch_size, 16, 16), dtype=torch.float32, device="cpu", pin_memory=True)
render(stars, out=out)
```

### Protocol

Run `20261231T082805Z_shared310` used the same 3.1.0 wheel on physical
GPU 1, CPU 36, with a 38 GiB PyTorch allocation limit. The GPU had no
compute processes at launch. Inputs were identical FP32 catalogs (seed
20261118) for the fitted three-Gaussian PSF and 16×16 stamps. Both
backends used Taylor order 2 with 8 subdivisions, midpoint 128, and
analytic FFT period 40 with bandwidth 3.

All methods and both backends reused one pre-touched pageable and one
pre-touched pinned output, with the first 256 entries used for small
batches. Inputs stayed pageable. Each method occupied each position once
over seven rounds. Backend and destination order alternated. Each case
used two warmups and seven timed calls alternating forward and reversed
catalogs. We report the median of the seven round medians. Compilation,
preparation, pinning and validation were excluded. All final outputs in
each round met both 1e-5 thresholds. The [historical reference measurements](../papers/point_source/v2.1/evidence/table2.csv)
used separately tuned grids and batch sizes.

### Reproduction

Run from the repository root after installing the wheel. Use a free A100
and select a CPU on the same NUMA node. The shared-buffer run used physical GPU 1.

```sh
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
FIT=papers/point_source/v1.18/evidence/timing/main/psf_gaussian_fit.npy
taskset -c 36 python test/compare_cuda.py "$FIT" > timings.jsonl
```

[Shared-buffer samples and peak allocations](cuda-3.1.0-shared.jsonl) ·
[Summary and round ranges](cuda-3.1.0-shared.csv) ·
[Accuracy maxima](cuda-3.1.0-accuracy.json)

Wheel SHA256 `1042c70ae5ef83928e206fffc55c1b48bc8d452343a3b2c75527555f56a3fd0f`.
