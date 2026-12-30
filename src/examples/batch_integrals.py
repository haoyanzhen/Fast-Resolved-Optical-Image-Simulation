"""Batch render in local edge coordinates. No telescope or external files needed."""
import argparse

import torch

from frois import GaussianPSF, PhaseArchive, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["torch", "cuda"], default="torch")
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--method", default="fft_xy",
                        choices=["erf", "midpoint_xy", "midpoint_2d", "taylor_xy",
                                 "taylor_2d", "fft_xy", "fft_2d"])
    args = parser.parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if args.backend == "cuda" and device != "cuda":
        parser.error("The native backend requires a CUDA device")
    print("FROIS renderer", args.backend, device, args.method)
    psf = GaussianPSF([(1., 0., 0., .9, .8)])
    stars = torch.tensor([[8.25, 8.1, 1.], [8.4, 8.75, 100.]], device=device)
    render = prepare(args.method, psf, (16, 16), device, backend=args.backend)
    output = torch.empty((len(stars), 16, 16), device="cpu")
    render(stars, out=output)
    print("Grid and window fluxes:", render.grid, output.sum((1, 2)))
    # Small demonstration only. Quantization depends on grid and PSF.
    archive = PhaseArchive(prepare("erf", psf, (16, 16), device, backend=args.backend), grid=32)
    print("Phase lookup:", archive(stars).sum((1, 2)))


if __name__ == "__main__":
    main()
