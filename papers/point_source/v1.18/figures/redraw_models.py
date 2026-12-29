"""Draw PSFs, response maps and extended kernels from the archived model arrays."""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


FIXTURES = (
    "axis_aligned_elliptical",
    "three_gaussian_project",
    "moffat_beta2.5",
    "sampled_optical",
)
TITLES = (
    "(a) Elliptical Gaussian",
    "(b) Three-Gaussian",
    "(c) Moffat",
    "(d) Tabulated optical PSF",
)
RESPONSE_TITLES = (
    "(a) Shared, separable",
    "(b) Shared, coupled",
    "(c) Varying: low contrast",
    "(d) Varying: high contrast",
)
KERNEL_SIZES = (16, 32, 64, 128)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "pdf.fonttype": 42,
    "axes.linewidth": 0.65,
    "xtick.major.size": 2.7,
    "ytick.major.size": 2.7,
})


def extract_models(root, psf_path, metadata_path):
    experiments = root / "experiments"
    paper06 = next(experiments.glob("PAPER06_*"))
    paper07 = next(experiments.glob("PAPER07_*"))
    paper09 = next(experiments.glob("PAPER09_*"))
    paper11 = next(experiments.glob("PAPER11_*"))
    sys.path[:0] = [str(paper06 / "reference"), str(paper07 / "methods"),
                    str(paper09 / "methods")]
    from paper_benchmark import accuracy
    import pixel_table
    import special

    config_path = paper11 / "configs" / "paper11_accuracy.json"
    config = json.loads(config_path.read_text())
    fixtures = {fixture.name: fixture for fixture in accuracy.FIXTURES}
    centered_star = np.array([[8.0, 8.0, 1.0]])
    assert all(fixtures[name].shape == tuple(config["shape_yx"]) for name in FIXTURES)
    psf_images = [
        accuracy.reference(centered_star, fixtures[name], config["reference_order"])[0]
        for name in FIXTURES
    ]
    response_path = paper09 / "configs" / "pixel_response_10x10.csv"
    response_fixtures = pixel_table.fixtures(response_path)
    separable, coupled, varying = (response_fixtures[name] for name in (
        "pixel_shared_separable", "pixel_shared_coupled", "pixel_varying_coupled"
    ))
    varying_matrices = varying.full
    contrast = np.ptp(varying_matrices, axis=(-2, -1))
    least, most = [tuple(map(int, np.unravel_index(idx, contrast.shape)))
                   for idx in (contrast.argmin(), contrast.argmax())]
    response_maps = [separable.full[0, 0], coupled.full[0, 0],
                     varying_matrices[least], varying_matrices[most]]
    np.testing.assert_array_equal(coupled.full[0, 0],
                                  np.loadtxt(response_path, delimiter=","))

    extended_path = (paper07 / "runs" / "20261124T084553Z_a100_special"
                     / "config" / "effective.json")
    extended = json.loads(extended_path.read_text())
    kernels = {f"kernel_{k}": special.extended_kernel(k, extended)[1] for k in KERNEL_SIZES}
    np.savez_compressed(psf_path, psf_images=psf_images, pixel_response=response_maps,
                        kernel_span=extended["kernel_span_pixels"], **kernels)
    metadata_path.write_text(json.dumps({
        "psf_reference": [str(config_path.relative_to(root)), *FIXTURES],
        "psf_reference_function": str(
            (paper06 / "reference" / "paper_benchmark" / "accuracy.py").relative_to(root)
        ),
        "psf_star_x_y_flux": centered_star[0].tolist(),
        "response_template": str(response_path.relative_to(root)),
        "varying_pixel_yx": {"least": least, "most": most},
        "extended_config": str(extended_path.relative_to(root)),
        "extended_kernel_function": str((paper07 / "methods" / "special.py").relative_to(root)),
        "extended_kernel_sizes": list(KERNEL_SIZES),
    }, indent=2, ensure_ascii=False) + "\n")


def map_figure(data, titles, extents, ticks, axis_unit, bar_label, cmap, out,
               panel_width=2.05, limits=None):
    fig, axes = plt.subplots(1, 4, figsize=(4 * panel_width, 2.16))
    fig.subplots_adjust(left=.072, right=.896, bottom=.212, top=.893, wspace=.20)
    for index, (ax, image, title, extent) in enumerate(zip(axes, data, titles, extents)):
        image_handle = ax.imshow(image, extent=extent, origin="lower", cmap=cmap,
                                 interpolation="nearest", aspect="equal",
                                 vmin=limits[0] if limits else None,
                                 vmax=limits[1] if limits else None)
        ax.set_title(title, loc="center", pad=7, fontsize=8.2)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xlabel(rf"$x$ ({axis_unit})")
        if index:
            ax.tick_params(axis="y", labelleft=False)
        else:
            ax.set_ylabel(rf"$y$ ({axis_unit})")
        ax.tick_params(labelsize=8)
    bar = fig.colorbar(image_handle, cax=fig.add_axes([.911, .23, .013, .62]))
    bar.ax.tick_params(labelsize=7.5)
    bar.set_label(bar_label, fontsize=8.2, labelpad=5)
    fig.savefig(out)
    plt.close(fig)


def draw_models(archive, out):
    with np.load(archive, allow_pickle=False) as data:
        psfs = np.arcsinh(data["psf_images"] / 1e-3)
        map_figure(
            psfs, TITLES, [(-8, 8, -8, 8)] * 4,
            [-8, -4, 0, 4, 8], "pixel", r"$\operatorname{asinh}(I/I_0)$", "gray",
            out / "revision-psf-models.pdf", limits=(0, float(psfs.max())),
        )
        response = data["pixel_response"]
        map_figure(
            response, RESPONSE_TITLES, [(-.5, .5, -.5, .5)] * 4,
            [-.5, 0, .5], "pixel", "Response weight", "viridis",
            out / "revision-pixel-response-model.pdf",
            limits=(float(response.min()), float(response.max())),
        )
        span = float(data["kernel_span"])
        density = [data[f"kernel_{k}"] / (span / k)**2 for k in KERNEL_SIZES]
        map_figure(
            density, [rf"({letter}) $K={k}$" for letter, k in zip("abcd", KERNEL_SIZES)],
            [(-span / 2, span / 2, -span / 2, span / 2)] * 4,
            [-4, -2, 0, 2, 4], "pixel", r"Weight / pixel$^2$", "magma",
            out / "revision-extended-source-model.pdf",
            limits=(0, max(float(kernel.max()) for kernel in density)),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--solving-root", type=Path,
                        help="Regenerate archived model arrays using the experiment code")
    args = parser.parse_args()
    args.evidence.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    archive = args.evidence / "model-arrays.npz"
    if args.solving_root:
        extract_models(args.solving_root, archive, args.evidence / "model-provenance.json")
    draw_models(archive, args.output)
