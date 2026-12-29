"""Extend the two frequency-grid factored operators to two larger batches."""
import benchmark

benchmark.CUDA_BATCHES = {
    "midpoint_xy": (40000, 80000),
    "fft_xy": (40000, 80000),
}

if __name__ == "__main__":
    benchmark.main()
