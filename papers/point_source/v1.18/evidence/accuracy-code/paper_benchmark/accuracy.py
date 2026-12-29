"""Phase-resolved, deterministic accuracy benchmarks for pixel integration."""

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from itertools import product
import json
import os
from pathlib import Path
import platform

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy import integrate
from scipy.interpolate import RectBivariateSpline
from scipy.special import j1
import torch

from . import methods


SEED = 20261118
FLUXES = (1.0, 1e3, 1e6)
SCREEN_LIMIT = 1e-5
METRICS = (
    "pixel_max_abs",
    "pixel_max_peak_relative",
    "pixel_max_relative_on_bright_pixels",
    "stamp_flux_relative",
    "pixel_centroid_distance_pix",
)
MAIN_OPTIONS = {
    "taylor": (5, 2),
    "taylor_separable": (5, 2),
    "fft": (32, None),
    "fft_separable": (32, None),
}


@dataclass(frozen=True)
class Fixture:
    name: str
    psf: str
    width: float = 1.5
    shape: tuple = (16, 16)
    origin: tuple = (0, 0)


FIXTURES = (
    Fixture("gaussian_narrow", "gaussian", 0.8),
    Fixture("gaussian_nominal", "gaussian"),
    Fixture("gaussian_broad", "gaussian", 3.0),
    Fixture("gaussian_translated_rectangular", "gaussian", 1.5, (16, 24), (19, 31)),
    Fixture("axis_aligned_elliptical", "elliptical_gaussian"),
    Fixture("three_gaussian", "triple_gaussian"),
    Fixture("three_gaussian_project", "project_triple_gaussian"),
    Fixture("moffat_beta2.5", "moffat"),
    Fixture("sampled_optical", "numeric"),
)


def make_cases(fixture, phase_count, random_count):
    height, width = fixture.shape
    anchors = {
        "interior": (width // 2 - 1, height // 2 - 1),
        "left_edge": (0, height // 2 - 1),
        "corner": (width - 1, 0),
    }
    phases = np.arange(phase_count) / phase_count
    cases = []
    for geometry, (x, y) in anchors.items():
        for i, (dx, dy) in enumerate(product(phases, repeat=2)):
            cases.append((geometry, "grid", x + dx, y + dy, FLUXES[i % len(FLUXES)]))
        for dx, dy in ((1e-6, 1 - 1e-6), (1 - 1e-6, 1e-6)):
            cases.append((geometry, "seam", x + dx, y + dy, 1e6))
        for dx, dy in ((0.0, 0.0), (0.5, 0.5)):
            for flux in FLUXES:
                cases.append((geometry, "flux_control", x + dx, y + dy, flux))
    rng = np.random.default_rng(SEED)
    for dx, dy in rng.uniform(size=(random_count, 2)):
        x, y = anchors["interior"]
        cases.append(("interior", "off_grid", x + dx, y + dy, 1e3))
    abs_xy = np.array([[x, y] for _, _, x, y, _ in cases]) + fixture.origin
    local = abs_xy - fixture.origin
    rows = np.column_stack((local, [case[-1] for case in cases]))
    case_table = [
        {"index": i, "geometry": geometry, "kind": kind, "local_xy": [x, y],
         "absolute_xy": abs_xy[i].tolist(), "phase_xy": [x % 1, y % 1], "flux": flux}
        for i, (geometry, kind, x, y, flux) in enumerate(cases)
    ]
    return rows, case_table


def gauss_reference(rows, fixture, order):
    nodes, weights = leggauss(order)
    phase = (nodes + 1) / 2
    weights = weights / 2
    height, width = fixture.shape
    x = np.arange(width)[:, None] + phase
    y = np.arange(height)[:, None] + phase
    images = np.zeros((len(rows), height, width))
    for weight, dx, dy, sx, sy in methods.gaussian_components(fixture.psf, fixture.width):
        u = (x - (rows[:, 0] + dx)[:, None, None]) / sx
        v = (y - (rows[:, 1] + dy)[:, None, None]) / sy
        ix = np.exp(-0.5 * u**2) @ weights / (np.sqrt(2 * np.pi) * sx)
        iy = np.exp(-0.5 * v**2) @ weights / (np.sqrt(2 * np.pi) * sy)
        images += weight * iy[:, :, None] * ix[:, None, :]
    return images * rows[:, 2, None, None]


def moffat_density(x, y, width):
    beta = 2.5
    alpha = width / (2 * np.sqrt(np.expm1(np.log(2) / beta)))
    return (beta - 1) / (np.pi * alpha**2) * (1 + (x**2 + y**2) / alpha**2)**(-beta)


def moffat_reference(rows, fixture, order):
    nodes, weights = leggauss(order)
    points = (nodes + 1) / 2
    weights = weights / 2
    height, width = fixture.shape
    xs = np.arange(width)[:, None] + points
    ys = np.arange(height)[:, None] + points
    images = []
    for x, y, flux in rows:
        density = moffat_density(xs[None, :, None, :] - x, ys[:, None, :, None] - y, fixture.width)
        images.append(flux * (density @ weights @ weights))
    return np.stack(images)


def numeric_reference(rows, fixture):
    x_nodes, y_nodes, table = methods.numeric_table(fixture.width)
    spline = RectBivariateSpline(y_nodes, x_nodes, table, kx=1, ky=1)
    height, width = fixture.shape
    images = np.empty((len(rows), height, width))
    for i, (x, y, flux) in enumerate(rows):
        xb = np.clip(np.arange(width + 1) - x, x_nodes[0], x_nodes[-1])
        yb = np.clip(np.arange(height + 1) - y, y_nodes[0], y_nodes[-1])
        images[i] = [
            [flux * spline.integral(ylo, yhi, xlo, xhi)
             for xlo, xhi in zip(xb[:-1], xb[1:])]
            for ylo, yhi in zip(yb[:-1], yb[1:])
        ]
    return images


def numeric_audit(rows, fixture):
    # 沿表格节点切分像素，在各子区域对双线性多项式精确积分
    x_nodes, y_nodes, table = methods.numeric_table(fixture.width)
    height, width = fixture.shape

    def weights_for_bins(edges, nodes):
        start = nodes[:-1]
        step = np.diff(nodes)
        lo = np.clip((edges[:-1, None] - start) / step, 0, 1)
        hi = np.clip((edges[1:, None] - start) / step, 0, 1)
        right = step * (hi**2 - lo**2) / 2
        left = step * (hi - lo) - right
        return np.pad(left, ((0, 0), (0, 1))) + np.pad(right, ((0, 0), (1, 0)))

    images = []
    for x, y, flux in rows:
        wx = weights_for_bins(np.arange(width + 1) - x, x_nodes)
        wy = weights_for_bins(np.arange(height + 1) - y, y_nodes)
        images.append(flux * wy @ table @ wx.T)
    return np.stack(images)


def continuous_numeric_parent(rows, fixture):
    """生成插值表前的环形孔径和偏移晕解析模型。"""
    x_nodes, y_nodes, _ = methods.numeric_table(fixture.width)
    height, width = fixture.shape
    x_step = 2 * 1.616339948310703 / fixture.width
    eps = 0.28

    def intensity(x, y):
        def airy(argument):
            numerator = 2 * (j1(argument) - eps * j1(eps * argument))
            amplitude = np.divide(numerator, (1 - eps**2) * argument,
                                  out=np.ones_like(argument), where=argument != 0)
            return amplitude**2

        return airy(x_step * np.hypot(x, y)) + 0.035 * airy(
            x_step / 1.55 * np.hypot(x - 0.71 * fixture.width, y + 0.33 * fixture.width)
        )

    nodes, weights = leggauss(256)
    scale_x, scale_y = (x_nodes[-1] - x_nodes[0]) / 2, (y_nodes[-1] - y_nodes[0]) / 2
    sample_x = x_nodes[0] + (nodes + 1) * scale_x
    sample_y = y_nodes[0] + (nodes + 1) * scale_y
    total = (scale_y * weights) @ intensity(sample_x[None, :], sample_y[:, None]) @ (scale_x * weights)
    nodes, weights = leggauss(24)
    images = []
    for x, y, flux in rows:
        bx = np.clip(np.arange(width + 1) - x, x_nodes[0], x_nodes[-1])
        by = np.clip(np.arange(height + 1) - y, y_nodes[0], y_nodes[-1])
        sx, sy = np.diff(bx) / 2, np.diff(by) / 2
        px = bx[:-1, None] + sx[:, None] * (nodes + 1)
        py = by[:-1, None] + sy[:, None] * (nodes + 1)
        value = intensity(px[None, :, None, :], py[:, None, :, None])
        images.append(flux / total * sy[:, None] * (value @ weights @ weights) * sx[None, :])
    return np.stack(images)


def reference(rows, fixture, order):
    if fixture.psf == "moffat":
        return moffat_reference(rows, fixture, order)
    if fixture.psf == "numeric":
        return numeric_reference(rows, fixture)
    return gauss_reference(rows, fixture, order)


def error_metrics(images, ref):
    if images.shape != ref.shape or not np.isfinite(images).all():
        raise ValueError(f"Invalid rendered images, reference {ref.shape}, output {images.shape}")
    images = images.astype(np.float64, copy=False)
    delta = np.abs(images - ref)
    ref_peak = ref.max(axis=(1, 2))
    bright = ref >= 1e-3 * ref_peak[:, None, None]
    ref_flux = ref.sum(axis=(1, 2))
    flux = images.sum(axis=(1, 2))
    if np.any(flux <= 0) or np.any(ref_flux <= 0):
        raise ValueError("Nonpositive integrated stamp flux")
    yy, xx = np.indices(ref.shape[-2:]) + 0.5
    delta_weight = images / flux[:, None, None] - ref / ref_flux[:, None, None]
    return np.column_stack((
        delta.max(axis=(1, 2)),
        delta.max(axis=(1, 2)) / ref_peak,
        np.divide(delta, ref, out=np.zeros_like(delta), where=bright).max(axis=(1, 2)),
        np.abs(flux - ref_flux) / ref_flux,
        np.hypot((delta_weight * xx).sum(axis=(1, 2)),
                 (delta_weight * yy).sum(axis=(1, 2))),
    ))


def summarize(errors, case_indices):
    result = {}
    for name, column in zip(METRICS, errors.T):
        result[name] = {
            "median": float(np.median(column)),
            "p95": float(np.quantile(column, 0.95)),
            "max": float(column.max()),
            "worst_case_index": int(case_indices[int(np.argmax(column))]),
        }
    return result


def sample_indices(cases, sparse=False):
    counts = {}
    chosen = []
    for case in cases:
        geometry, kind = case["geometry"], case["kind"]
        if kind == "grid" and all(phase in (0.0, 0.5) for phase in case["phase_xy"]):
            counts[geometry] = counts.get(geometry, 0) + 1
            if not sparse or counts[geometry] in (1, 4):
                chosen.append(case["index"])
        elif not sparse and kind in ("seam", "off_grid"):
            chosen.append(case["index"])
    return np.array(chosen, dtype=int)


def render(method, fixture, rows, dtype, device, oversample=None, order=None):
    opts = {}
    if oversample is not None:
        opts["oversample"] = oversample
    if order is not None:
        opts["order"] = order
    model = methods.prepare(method, fixture.psf, fixture.shape, device, dtype, fwhm=fixture.width, **opts)
    rows = torch.as_tensor(rows, dtype=dtype, device=device)
    chunk_size = 4 if method == "fft" else 32
    with torch.inference_mode():
        return np.concatenate([model(batch).detach().cpu().numpy() for batch in rows.split(chunk_size)])


def convergence_specs(fixture):
    if fixture.name not in {"gaussian_narrow", "gaussian_nominal", "three_gaussian",
                            "three_gaussian_project", "moffat_beta2.5", "sampled_optical"}:
        return
    for method in ("taylor", "taylor_separable", "fft", "fft_separable"):
        if not methods.supports(method, fixture.psf):
            continue
        if method.startswith("taylor"):
            orders = (0, 2) if fixture.psf == "moffat" else (0, 2, 4)
            yield from ((method, n, order) for n, order in product((2, 5, 10, 20), orders))
        else:
            yield from ((method, n, None) for n in (8, 16, 32, 64))


def screen(errors):
    passed = (errors[:, 1] <= SCREEN_LIMIT) & (errors[:, 3] <= SCREEN_LIMIT)
    return {"limit_each": SCREEN_LIMIT, "count_pass": int(passed.sum()),
            "count_total": len(passed), "all_pass": bool(passed.all())}


def quad_audit(rows, fixture, ref_ids):
    if fixture.psf == "numeric":
        return numeric_audit(rows, fixture)
    components = (
        None if fixture.psf == "moffat"
        else methods.gaussian_components(fixture.psf, fixture.width)
    )
    height, width = fixture.shape
    # 在远离截断边界的峰值、翼部和角点做独立 QUADPACK 标量积分核验
    pixels = {(height // 2 - 1, width // 2 - 1), (1, width - 2), (height - 1, 0)}
    maximum = 0.0
    error_max = 0.0
    for x, y, flux in rows:
        x_center = int(np.clip(x, 0, width - 1))
        y_center = int(np.clip(y, 0, height - 1))
        for iy, ix in sorted(pixels | {(y_center, x_center)}):
            def density(v, u):
                u -= x
                v -= y
                if components is None:
                    return moffat_density(u, v, fixture.width)
                return sum(
                    w * np.exp(-0.5 * (((u - dx) / sx)**2 + ((v - dy) / sy)**2))
                    / (2 * np.pi * sx * sy)
                    for w, dx, dy, sx, sy in components
                )

            value, estimate = integrate.dblquad(
                density, ix, ix + 1, iy, iy + 1, epsabs=1e-13, epsrel=1e-13,
            )
            maximum = max(maximum, abs(value - ref_ids[iy, ix] / flux))
            error_max = max(error_max, estimate)
    return {"max_absolute_unit_flux_disagreement": maximum, "max_reported_quad_error": error_max}


def run_fixture(fixture, args):
    rows, cases = make_cases(fixture, args.phases, args.random_cases)
    ref = reference(rows, fixture, 24)
    for case, ref_stamp, row in zip(cases, ref, rows):
        case["reference_stamp_flux"] = float(ref_stamp.sum())
        case["reference_flux_fraction_outside_stamp"] = float(1 - ref_stamp.sum() / row[2])
    audit_ids = sample_indices(cases)
    if fixture.psf == "numeric":
        lower = numeric_audit(rows[audit_ids], fixture)
        scalar_audit = None
        reference_name = "FITPACK degree-1 spline antiderivative vs analytical bin-integrated hat weights"
    else:
        lower = reference(rows[audit_ids], fixture, 12)
        scalar_audit = quad_audit(rows[audit_ids[:1]], fixture, ref[audit_ids[0]])
        reference_name = "Gauss-Legendre orders 24/12 vs representative pixel scipy.integrate.dblquad"
    audit = summarize(error_metrics(lower, ref[audit_ids]), audit_ids)
    if audit["pixel_max_peak_relative"]["max"] > 1e-10 or (
        scalar_audit is not None and scalar_audit["max_absolute_unit_flux_disagreement"] > 1e-12
    ):
        raise RuntimeError(f"Independent reference cross-check failed for {fixture.name}")
    result = {
        "fixture": asdict(fixture),
        "cases": cases,
        "reference_audit": {"implementation": reference_name, "case_count": len(audit_ids),
                            "metrics": audit, "scalar_quadpack": scalar_audit},
        "records": [],
        "excluded": [],
    }
    if fixture.psf == "numeric":
        table = methods.numeric_table(fixture.width)
        result["psf_fixture"] = {
            "kind": "sampled optical PSF, pre-pixel-response",
            "node_count_xy": [len(table[0]), len(table[1])],
            "node_pitch_xy": [float(np.diff(table[0])[0]), float(np.diff(table[1])[0])],
            "values_sha256_float64": sha256(np.asarray(table[2], dtype="<f8").tobytes()).hexdigest(),
            "reconstruction": "bilinear and exactly unit integrated flux, zero beyond node grid",
        }
        parent_truth = continuous_numeric_parent(rows[audit_ids], fixture)
        result["psf_fixture"]["interpolation_vs_continuous_parent"] = {
            "support": "identical finite table box; both profiles normalized on that box",
            "reference": "annular Airy plus displaced halo, 256-point GL normalization, 24-point GL pixel integral",
            "metrics": summarize(error_metrics(ref[audit_ids], parent_truth), audit_ids),
        }
    elif fixture.psf == "moffat":
        result["psf_fixture"] = {"kind": "circular Moffat", "beta": 2.5}
    else:
        result["psf_fixture"] = {
            "kind": "Gaussian mixture",
            "parameters": ["flux_fraction", "dx_pix", "dy_pix", "sigma_x_pix", "sigma_y_pix"],
            "components": methods.gaussian_components(fixture.psf, fixture.width),
        }
    picks = [c["index"] for c in cases if c["kind"] == "off_grid"] if fixture.psf == "numeric" else []
    illustration = picks[0] if picks else next(
        c["index"] for c in cases if c["geometry"] == "interior"
        and c["kind"] == "grid" and c["phase_xy"] == [0.5, 0.5]
    )
    ref_image = ref[illustration]
    result["illustration"] = {"case": illustration, "reference": ref_image.tolist(), "residuals": {}}
    full_indices = np.arange(len(cases))
    sparse = sample_indices(cases, sparse=True)
    specs = []
    for method in methods.METHODS:
        if args.method and method not in args.method:
            continue
        if not methods.supports(method, fixture.psf):
            result["excluded"].append({"method": method, "reason": "unsupported PSF class"})
            continue
        if args.device != "cpu" and (method == "scipy" or method.startswith("galsim")):
            result["excluded"].append({"method": method, "reason": "CPU-only baseline"})
            continue
        n, order = MAIN_OPTIONS.get(method, (None, None))
        dtypes = (torch.float64,) if method == "scipy" else tuple(args.dtypes)
        ids = sparse if method == "scipy" else full_indices
        specs.extend(("main", method, n, order, dtype, ids) for dtype in dtypes)
        if method == "fft_separable":
            specs.extend(("project_sampling", method, 64, None, dtype, ids) for dtype in dtypes)
    if args.convergence:
        for method, n, order in convergence_specs(fixture):
            if not args.method or method in args.method:
                dtype = torch.float64 if torch.float64 in args.dtypes else args.dtypes[0]
                specs.append(("convergence", method, n, order, dtype, audit_ids))
    for suite, method, n, order, dtype, ids in specs:
        images = render(method, fixture, rows[ids], dtype, args.device, n, order)
        errors = error_metrics(images, ref[ids])
        by_geometry = {}
        for geometry in ("interior", "left_edge", "corner"):
            mask = np.array([cases[i]["geometry"] == geometry for i in ids])
            if np.any(mask):
                by_geometry[geometry] = summarize(errors[mask], ids[mask])
        result["records"].append({
            "suite": suite, "method": method, "oversample": n, "order": order,
            "spacing_pix": 1 / n if n is not None else None,
            "dtype": str(dtype).split(".")[-1], "case_indices": ids.tolist(),
            "output_dtype": str(images.dtype), "metrics": summarize(errors, ids),
            "peak_and_flux_screen": screen(errors),
            "by_geometry": by_geometry, "values": errors.tolist(),
            "negative_pixel_min": float(images.min()),
        })
        if suite == "main" and dtype == torch.float64 and illustration in ids:
            residual = images[np.searchsorted(ids, illustration)].astype(np.float64) - ref_image
            result["illustration"]["residuals"][method] = residual.tolist()
    return result


def run_euclid_epsf(path, phases):
    """按探测器采样值评估外部 ePSF，并以重复积分作为对照。"""
    from astropy.io import fits
    from scipy.ndimage import map_coordinates, spline_filter

    quadrant = "4-4.E"
    with fits.open(path) as hdul:
        hdu = next(hdu for hdu in hdul if hdu.header.get("VISEXTNAME") == quadrant)
        header = hdu.header
        if (header["PSF_SAMP"] != 1.0 or header["POLDEG1"] != 2
                or header["POLNAME1"] != "XWIN_IMAGE" or header["POLNAME2"] != "YWIN_IMAGE"):
            raise ValueError("Euclid PSFEx header differs from the audited format")
        # 在 FITS 上下文多项式的参考零点，ePSF 恰等于第一幅基图像
        native = np.asarray(hdu.data["PSF_MASK"][0, 0], dtype=np.float64)
        context = [float(header["POLZERO1"]), float(header["POLZERO2"])]
    kernel = native / native.sum()
    coeff = spline_filter(kernel, order=3, mode="constant")
    yy, xx = np.indices(kernel.shape, dtype=np.float64)
    nodes, weights = leggauss(12)
    step, weight = nodes / 2, weights / 2
    rows = []
    for dx, dy in product(np.arange(phases) / phases, repeat=2):
        direct = map_coordinates(coeff, [yy - dy, xx - dx], order=3, mode="constant",
                                 prefilter=False)
        averaged = sum(
            wx * wy * map_coordinates(coeff, [yy - dy + sy, xx - dx + sx], order=3,
                                      mode="constant", prefilter=False)
            for sx, wx in zip(step, weight) for sy, wy in zip(step, weight)
        )
        rows.append({
            "phase_xy_from_pixel_center": [float(dx), float(dy)],
            "reference_stamp_sum": float(direct.sum()),
            "double_integrated_stamp_sum": float(averaged.sum()),
            "peak_relative_change_if_double_integrated": float(
                np.max(np.abs(averaged - direct)) / direct.max()),
            "centered_native_reproduction_max_abs": (
                float(np.max(np.abs(direct - kernel))) if dx == dy == 0 else None
            ),
        })
    return {
        "fixture": path.name, "source_sha256": sha256(path.read_bytes()).hexdigest(),
        "quadrant": quadrant, "polynomial_context_fits_xy": context,
        "sampling_pix": 1.0, "supports_optical_integrators": False,
        "operator": "evaluate native pixel-convolved PSFEx samples using cubic spline interpolation",
        "double_integration_control": "apply a second unit top-hat intentionally, 12-point quadrature",
        "truncation": "native 21x21 support with zero outside, negative wings retained",
        "rows": rows,
    }


def write_json(path, data):
    temp = path.with_suffix(".pending")
    temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    temp.replace(path)


def plots(results, output, phases):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    peak_metric = "pixel_max_peak_relative"
    peak_col = METRICS.index(peak_metric)
    for result in results:
        fixture_name = result["fixture"]["name"]
        arms = [r for r in result["records"] if r["suite"] == "main"
                and r["dtype"] == "float64" and len(r["case_indices"]) == len(result["cases"])]
        if not arms:
            continue
        lo = min(max(r["metrics"][peak_metric]["max"], 1e-16) for r in arms)
        hi = max(max(r["metrics"][peak_metric]["max"], 1e-16) for r in arms)
        count = len(arms)
        fig, axes = plt.subplots(3, count, figsize=(max(4 * count, 6), 8),
                                 layout="constrained", squeeze=False)
        for col, arm in enumerate(arms):
            for row_index, geometry in enumerate(("interior", "left_edge", "corner")):
                grid = np.full((phases, phases), np.nan)
                for i, case_id in enumerate(arm["case_indices"]):
                    case = result["cases"][case_id]
                    if case["geometry"] == geometry and case["kind"] == "grid":
                        dx, dy = case["phase_xy"]
                        grid[int(round(dy * phases)), int(round(dx * phases))] = arm["values"][i][peak_col]
                image = axes[row_index, col].imshow(
                    np.log10(np.maximum(grid, lo / 100)), origin="lower",
                    extent=(-0.5 / phases, 1 - 0.5 / phases, -0.5 / phases, 1 - 0.5 / phases),
                    vmin=np.log10(lo / 100), vmax=np.log10(hi), cmap="viridis",
                )
                if row_index == 0:
                    axes[row_index, col].set_title(arm["method"])
                if col == 0:
                    axes[row_index, col].set_ylabel(geometry + "\nphase y")
                if row_index == 2:
                    axes[row_index, col].set_xlabel("phase x")
        fig.colorbar(image, ax=axes, shrink=0.85, label="log10(max pixel error / reference peak)")
        fig.suptitle(fixture_name.replace("_", " "))
        fig.savefig(output / f"phase_{fixture_name}.png", dpi=150)
        plt.close(fig)
        if fixture_name in {"gaussian_nominal", "three_gaussian", "three_gaussian_project",
                            "moffat_beta2.5", "sampled_optical"}:
            example = result["illustration"]
            ref = np.asarray(example["reference"])
            panels = [(name, np.asarray(raw) / ref.max()) for name, raw in example["residuals"].items()]
            if panels:
                fig, axes = plt.subplots(1, len(panels), figsize=(max(5.5, 3 * len(panels)), 3.6),
                                         layout="constrained", squeeze=False)
                limit = max(max(np.max(np.abs(panel)) for _, panel in panels), 1e-16)
                for ax, (label, pixels) in zip(axes[0], panels):
                    image = ax.imshow(pixels, cmap="RdBu_r", origin="lower", vmin=-limit, vmax=limit)
                    ax.set_title(label)
                    ax.set_xlabel("pixel x")
                axes[0, 0].set_ylabel("pixel y")
                fig.colorbar(image, ax=axes, label="signed pixel residual / reference peak")
                dx, dy = result["cases"][example["case"]]["phase_xy"]
                fig.suptitle(f"{fixture_name.replace('_', ' ')}, phase ({dx:.4g}, {dy:.4g})")
                fig.savefig(output / f"residual_{fixture_name}.png", dpi=150)
                plt.close(fig)
    arms = [(r["fixture"]["name"], r["records"]) for r in results
            if any(a["suite"] == "convergence" for a in r["records"])]
    if not arms:
        return
    fig, axes = plt.subplots(len(arms), 2, figsize=(13, 3.3 * len(arms)),
                             layout="constrained", squeeze=False)
    for (name, records), row in zip(arms, axes):
        for label, kind, ax in zip(("Taylor", "FFT"), ("taylor", "fft"), row):
            groups = {}
            for record in records:
                if record["suite"] == "convergence" and record["method"].startswith(kind):
                    key = (record["method"], record["order"])
                    groups.setdefault(key, []).append(
                        (record["oversample"], record["metrics"][peak_metric]["max"])
                    )
            for (method, order), values in groups.items():
                x, y = zip(*sorted(values))
                ax.loglog(x, np.maximum(y, 1e-16), "o--" if method.endswith("separable") else ".-",
                          label=f"{method}, order {order}" if order is not None else method)
            ax.set(title=f"{name} / {label}", xlabel="subdivisions per pixel",
                   ylabel="worst peak-relative error")
            if groups:
                ax.axhline(1e-5, color="gray", linestyle=":", linewidth=1)
                ax.legend(fontsize=7)
    fig.savefig(output / "convergence.png", dpi=160)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epsf", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--float", dest="precisions", action="append", choices=("32", "64"))
    parser.add_argument("--fixture", action="append", choices=[f.name for f in FIXTURES])
    parser.add_argument("--method", action="append", choices=methods.METHODS)
    parser.add_argument("--phases", type=int, default=8)
    parser.add_argument("--random-cases", type=int, default=16)
    parser.add_argument("--no-convergence", action="store_false", dest="convergence")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)
    if args.phases < 2 or args.phases % 2 or args.random_cases < 0 or args.threads < 1:
        parser.error("phases must be even and at least 2; random-cases nonnegative; threads positive")
    args.dtypes = tuple(getattr(torch, f"float{x}") for x in (args.precisions or ["32", "64"]))
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=True)
    versions = {"python": platform.python_version()}
    for name in ("torch", "numpy", "scipy", "galsim", "astropy"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    manifest = {
        "phase_grid_per_axis": args.phases, "random_phase_count": args.random_cases,
        "random_seed": SEED, "source_flux_levels": list(FLUXES),
        "device": args.device, "torch_threads": torch.get_num_threads(),
        "platform": platform.platform(),
        "parallelism_environment": {
            key: os.environ.get(key)
            for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
        },
        "versions": versions,
        "source_sha256": {
            path.name: sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__), Path(methods.__file__))
        },
        "metric_names": METRICS,
        "definitions": {
            "pixel_max_abs": "max absolute pixel residual in input flux units",
            "pixel_max_peak_relative": "max absolute pixel residual divided by reference stamp peak",
            "pixel_max_relative_on_bright_pixels": "max per-pixel relative error with reference pixel >= 0.1% of reference peak",
            "stamp_flux_relative": "absolute stamp sum difference divided by reference stamp sum (same finite support)",
            "pixel_centroid_distance_pix": "Euclidean difference of normalized stamp pixel-center first moments",
        },
        "results": [],
    }
    results = []
    for fixture in FIXTURES:
        if args.fixture and fixture.name not in args.fixture:
            continue
        print(f"accuracy {fixture.name} ...", flush=True)
        result = run_fixture(fixture, args)
        results.append(result)
        name = f"{fixture.name}.json"
        write_json(args.output / name, result)
        manifest["results"].append({
            "fixture": fixture.name, "file": name, "case_count": len(result["cases"]),
            "reference_audit": result["reference_audit"],
            "records": [
                {k: v for k, v in r.items() if k not in {"values", "case_indices", "by_geometry"}}
                | {"sample_count": len(r["case_indices"])}
                for r in result["records"]
             ],
            "excluded": result["excluded"],
        })
        write_json(args.output / "summary.json", manifest)
        print(f"accuracy {fixture.name}: {len(result['records'])} arms", flush=True)
    if args.epsf:
        epsf = run_euclid_epsf(args.epsf, args.phases)
        write_json(args.output / "euclid_epsf_control.json", epsf)
        manifest["epsf_control"] = "euclid_epsf_control.json"
    if not args.no_plots:
        plots(results, args.output, args.phases)
    write_json(args.output / "summary.json", manifest)


if __name__ == "__main__":
    main()
