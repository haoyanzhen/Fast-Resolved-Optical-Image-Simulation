"""Batch render in local edge coordinates. No telescope or external files needed."""
import torch

from frois import GaussianPSF, PhaseArchive, prepare


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    psf = GaussianPSF([(1., 0., 0., .9, .8)])
    stars = torch.tensor([[8.25, 8.1, 1.], [8.4, 8.75, 100.]], device=device)
    render = prepare("fft_xy", psf, (16, 16), device)
    output = torch.empty((len(stars), 16, 16), device="cpu")
    render(stars, out=output)
    print("Grid and window fluxes:", render.grid, output.sum((1, 2)))
    # Small demonstration only. Quantization depends on grid and PSF.
    archive = PhaseArchive(prepare("erf", psf, (16, 16), device), grid=32)
    print("Phase lookup:", archive(stars).sum((1, 2)))


if __name__ == "__main__":
    main()
