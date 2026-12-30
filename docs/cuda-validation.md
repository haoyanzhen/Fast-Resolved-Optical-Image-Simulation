# A100 Gaussian integration validation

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

Measured on one A100 PCIe with CPU affinity 36 and a 38 GiB PyTorch allocation
limit. Both backends ran on the same GPU using the same 3.1.0 wheel.
The table shows microseconds per star, including upload and blocking return
to a reusable, pre-touched host buffer. The ratio divides PyTorch time by
native time at the listed batch size.

| Method | Stars per batch | PyTorch | Native CUDA | Speedup |
|---|---:|---:|---:|---:|
| erf | 16384 | 0.13798 | 0.11108 | 1.24× |
| taylor_xy | 16384 | 0.19271 | 0.11155 | 1.73× |
| midpoint_xy | 16384 | 0.45233 | 0.07460 | 6.06× |
| fft_xy | 16384 | 0.12912 | 0.07785 | 1.66× |
| taylor_2d | 16384 | 2.30042 | 0.08326 | 27.63× |
| midpoint_2d | 256 | 253.60531 | 2.12395 | 119.40× |
| fft_2d | 16384 | 0.37650 | 0.09506 | 3.96× |

For each method the two backends use identical FP32 inputs, a fitted
three-component PSF and 16×16 output. Taylor uses 8 subdivisions and
order 2, midpoint uses 128, and analytic FFT uses period 40 and bandwidth 3.
The 2-D midpoint batch is limited to 256 to fit the reference working set.
Its time cannot be ranked directly against the larger batches.
All timed cases passed both accuracy checks on the final output of each round.

The input seed is 20261118. Each of five rounds alternates backend order,
warms each backend twice, then takes seven samples alternating forward and
reversed catalogs. Reported times are medians of the five round medians.
Model preparation and compilation are excluded. FROIS allocates output
tensors and uses PyTorch FFT for inversion. The results describe these
specific batches. The [2.x reference measurements](../papers/point_source/v2.1/evidence/table2.csv)
use tuned grids and batch sizes, so they are a separate historical comparison.
For example, native erf here took 0.11108 µs/star, above the historical
0.09086 µs/star, while outperforming the matched PyTorch run.

### Reproduction

Run from the repository root after installing the wheel. Use a free A100
and select a CPU on the same NUMA node. The original run used physical GPU 1.

```sh
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
FIT=papers/point_source/v1.18/evidence/timing/main/psf_gaussian_fit.npy
taskset -c 36 python test/compare_cuda.py "$FIT" > timings.jsonl
```

[Per-round timings and peak allocations](cuda-3.1.0.jsonl) ·
[Accuracy maxima](cuda-3.1.0-accuracy.json)

Wheel SHA256 `1042c70ae5ef83928e206fffc55c1b48bc8d452343a3b2c75527555f56a3fd0f`.
