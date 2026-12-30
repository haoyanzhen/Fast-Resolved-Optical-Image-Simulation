# A100 Gaussian integration validation

FROIS 2.2.0.dev0, Linux, NVIDIA A100 80 GB PCIe, CUDA Toolkit 13.2,
PyTorch 2.13.0+cu132. The Python wheel includes Gaussian CUDA source.
The test process imported the unpacked wheel and compiled the source on first use.

## Acceptance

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

## Timing scope

The earlier CUDA01 isolated measurements used preallocated workspaces and
native cuFFT plans. FROIS owns the returned tensor and uses PyTorch FFT
for inversion. The shared validation GPU was used for correctness only.
No package-level speedup is inferred from those earlier measurements.
