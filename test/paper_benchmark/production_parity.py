"""Audit prepared benchmark integrators against the project component paths."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch

from frois._utils import Stamp
from frois.object import StarList
from frois.optics import TelescopeOptics
from frois import optics as project_optics
from .methods import (
    DEFAULT_OVERSAMPLE, PROJECT_FIT_SHA256, gaussian_components, prepare,
)


METHODS = ("erf", "taylor", "taylor_separable", "fft", "fft_separable")
PSFS = ("gaussian", "elliptical_gaussian", "project_triple_gaussian")
SHAPES = ((8, 8), (8, 12), (12, 8))
ORIGINS = ((0, 0), (23, -17), (4096, -2048))


def raw_project_result(optics, method, psf, shape, origin, stars):
    locations = stars[..., :2] + stars.new_tensor(origin)
    obj = StarList(torch.cat((locations, torch.zeros_like(stars[:, 2:3])), dim=1))
    stamp = Stamp(torch.zeros(shape, dtype=stars.dtype), *origin)
    integrators = {
        "erf": optics.core_pixel_erf_integrator,
        "taylor": optics.pixel_taylor_integrator,
        "taylor_separable": optics.core_pixel_taylor_separable_integrator,
        "fft": optics.core_pixel_fft_integrator,
        "fft_separable": optics.core_pixel_fft_separable_integrator,
    }
    images = []
    for weight, dx, dy, sx, sy in gaussian_components(psf, fwhm=1.5):
        opts = stars.new_tensor((weight / (2 * math.pi * sx * sy), dx + 128.5, dy + 128.5, sx, sy))
        result = integrators[method](obj, stamp, opts, withmag=False, output_value=True)
        images.append(result)
    return sum(images) * stars[:, 2, None, None]


def metric_rows():
    optics = TelescopeOptics(device=torch.device("cpu"))
    # 使用相同星表比较项目积分器和基准实现
    for dtype in (torch.float64, torch.float32):
        old = torch.get_default_dtype()
        torch.set_default_dtype(dtype)
        try:
            for shape in SHAPES:
                height, width = shape
                stars = torch.tensor(
                    [[width / 2 + 0.37, height / 2 - 0.11, 1.0],
                     [width / 2 - 0.438, height / 2 + 0.38, 3000.0],
                     [0.12, height - 0.25, 7.0]],
                    dtype=dtype,
                )
                for psf in PSFS:
                    for method in METHODS:
                        expected = prepare(method, psf, shape, "cpu", dtype)(stars)
                        tolerance = 1e-9 if dtype == torch.float64 else 5e-5
                        for origin in ORIGINS:
                            actual = raw_project_result(optics, method, psf, shape, origin, stars)
                            row = {
                                "method": method,
                                "profile": psf,
                                "dtype": str(dtype).removeprefix("torch."),
                                "stamp_height": height,
                                "stamp_width": width,
                                "origin_x": origin[0],
                                "origin_y": origin[1],
                                "oversample": DEFAULT_OVERSAMPLE.get(method),
                                "expected_shape": list(expected.shape),
                                "project_shape": list(actual.shape),
                                "comparison_limit_peak_relative": tolerance,
                            }
                            if actual.shape != expected.shape:
                                row["status"] = "shape_mismatch"
                            else:
                                absolute = (actual - expected).abs().flatten(start_dim=1)
                                num = absolute.amax(dim=1).double()
                                den = expected.abs().flatten(start_dim=1).amax(dim=1).double()
                                peak_relative = float((num / den).max())
                                row["max_absolute_per_unit_total_flux"] = float((num / stars[:, 2]).max())
                                row["max_absolute_over_reference_peak"] = peak_relative
                                row["status"] = "within_limit" if peak_relative <= tolerance else "over_limit"
                                # Keep the original comparison, and separately isolate the
                                # precision lost before integration when adding a CCD origin.
                                effective = stars.clone()
                                offset = stars.new_tensor(origin)
                                effective[:, :2] = (stars[:, :2] + offset) - offset
                                same = prepare(method, psf, shape, "cpu", dtype)(effective)
                                mismatch = (actual - same).abs().flatten(1).amax(1)
                                relative = mismatch / same.abs().flatten(1).amax(1)
                                row["input_roundoff_pix"] = float((effective - stars).abs().max())
                                row["same_input_peak_relative"] = float(relative.max())
                                row["same_input_pass"] = row["same_input_peak_relative"] <= tolerance
                            yield row
        finally:
            torch.set_default_dtype(old)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with torch.inference_mode():
        rows = list(metric_rows())
    status_counts = {}
    for row in rows:
        status = row["status"]
        status_counts[status] = status_counts.get(status, 0) + 1
    source = Path(project_optics.__file__)
    report = {
        "experiment": "production component parity with the prepared benchmark adapters",
        "scope": "CPU optical profiles with explicit total flux. Project component methods receive their native x/y and option conventions, with flux scaling applied uniformly to both arms.",
        "project_fit_source_sha256": PROJECT_FIT_SHA256,
        "project_optics_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "torch_version": torch.__version__,
        "status_counts": status_counts,
        "same_input_passed": sum(row.get("same_input_pass", False) for row in rows),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(status_counts))


if __name__ == "__main__":
    main()
