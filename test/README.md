# PSF regression and benchmarks

Run the module commands from the checkout root with FROIS installed or with PYTHONPATH=src. Plotting requires Matplotlib. GalSim is needed for GalSim comparisons. For the engineering accuracy check, supply the path to a NumPy file containing the 15 fitted Gaussian parameters.

```sh
python -m unittest test.benchmark.test_fft_stamp test.benchmark.test_separable_stamp
python -m test.benchmark.accuracy --psf-fit "$FROIS_PSF_FIT" --method fft_separable --method taylor_separable
python -m test.paper_benchmark.production_parity --output results/parity.json
python -m test.paper_benchmark.performance --profile smoke --device cpu --methods erf fft_separable taylor_separable --output results/prepared
```

Legacy drivers in benchmark/ cover combined timing, batch scaling and stamp scaling. Set FROIS_PSF_FIT to select an external fit and choose the working directory for their output files. memorycost.py plots historical measurements. plot_cuda_scaling.py reads measurement JSON.

In paper_benchmark/, performance.py measures prepared operators. native_performance.py measures the native project path and comparison methods using the recorded fit. accuracy.py resolves integration error by subpixel phase, matched.py times configurations at matched accuracy, and archiver.py measures template caching. bottleneck.py traces CUDA latency. performance_compare.py and bottleneck_plot.py summarize recorded runs. Use python -m test.paper_benchmark.<module> --help for each command.

The parity audit records discrepancies as well as agreements. Read the per-case status in the JSON. The CPU migration check reproduced all 270 upstream rows, including 63 over the audit threshold. Timing comparisons should identify operator path, device, dtype, shape, batch, warm-up, repetition count and transfer boundaries.
