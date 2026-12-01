#!/usr/bin/env python3
"""Blakely–Simpson HGM ridges and tilt-derivative edges for GEMS grids.

Reads gravity and reduced-to-pole magnetic bands from a GEMS feature stack
(``data_category`` tags ``gravity_data`` and ``magnetic_data``) or from
explicit ``--gravity-tif`` / ``--mag-tif`` rasters. Writes a finite float32
``.npy`` stack plus a JSON manifest. Nothing here is a submission raster.

Examples
--------
    python scripts/compute_geophysical_ridges.py \\
        --feature-tif data/raw/features.tif \\
        --output outputs/geophysical_ridges.npy

    python scripts/compute_geophysical_ridges.py \\
        --gravity-tif outputs/bouguer.tif \\
        --mag-tif outputs/rtp_magnetics.tif \\
        --output outputs/geophysical_ridges.npy
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gems.geophysical_ridges import (
    DEFAULT_SIGMAS,
    stack_potential_fields,
)

_GRAVITY = "gravity_data"
_MAGNETIC = "magnetic_data"


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.feature_tif is None and args.gravity_tif is None and args.mag_tif is None:
        parser.error("provide --feature-tif and/or --gravity-tif / --mag-tif")
    sigmas = tuple(args.sigma) if args.sigma else DEFAULT_SIGMAS
    output = Path(args.output)
    if output.suffix.lower() != ".npy":
        parser.error("--output must be a .npy path")

    fields, sources, pixel_size, grid = _load_fields(args, parser)
    stack, names = stack_potential_fields(
        fields,
        sigmas=sigmas,
        pixel_size=pixel_size,
        tdr_sigma=args.tdr_sigma,
    )
    if not np.all(np.isfinite(stack)):
        raise SystemExit("ridge stack contains non-finite values")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output, stack)
    manifest = {
        "schema_version": 1,
        "method": "blakely-simpson-hgm-tdr",
        "references": [
            "Blakely, R.J., and Simpson, R.W., 1986, Approximating edges of source bodies from magnetic or gravity anomalies: Geophysics, v. 51, p. 1494-1498.",
            "Grauch, V.J.S., and Cordell, L., 1987, Limitations of determining density or magnetic boundaries from the horizontal gradient of gravity or pseudogravity data: Geophysics, v. 52, p. 118-121.",
            "Miller, H.G., and Singh, V., 1994, Potential field tilt — a new concept for location of potential field sources: Journal of Applied Geophysics, v. 32, p. 213-217.",
        ],
        "channels": list(names),
        "shape": list(stack.shape),
        "dtype": "float32",
        "finite": True,
        "sigmas_px": list(sigmas),
        "tdr_sigma_px": float(sigmas[0] if args.tdr_sigma is None else args.tdr_sigma),
        "ridge_min_score": 2,
        "decay_radius_px": 3.0,
        "pixel_size_m": pixel_size,
        "nodata_policy": "Non-finite input samples are smoothly filled for the derivatives and written as 0 in the stack.",
        "sources": sources,
        "grid": grid,
        "output": str(output),
    }
    manifest_path = output.with_suffix(".json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"output={output} manifest={manifest_path} "
        f"shape={tuple(stack.shape)} channels={len(names)}"
    )
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compute Blakely–Simpson HGM ridges, prominence, 3 px decay, "
            "FFT vertical derivative, and tilt-derivative zero crossings."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--feature-tif",
        type=Path,
        help="GEMS feature stack. Bands tagged gravity_data / magnetic_data are used.",
    )
    parser.add_argument("--gravity-tif", type=Path, help="Single-grid Bouguer (or FAA) GeoTIFF")
    parser.add_argument("--mag-tif", type=Path, help="Single-grid reduced-to-pole magnetic GeoTIFF")
    parser.add_argument("--gravity-band", type=int, default=1, help="1-based band of --gravity-tif")
    parser.add_argument("--mag-band", type=int, default=1, help="1-based band of --mag-tif")
    parser.add_argument("--output", required=True, help="Finite float32 stack (.npy)")
    parser.add_argument(
        "--sigma",
        type=float,
        action="append",
        help="HGM smoothing scale in pixels. Repeat for several scales. Default: 1.0 and 2.5.",
    )
    parser.add_argument(
        "--tdr-sigma",
        type=float,
        default=None,
        help="Smoothing scale for the vertical derivative and TDR. Default: the first --sigma.",
    )
    return parser


def _load_fields(args: argparse.Namespace, parser: argparse.ArgumentParser):
    fields: list[tuple[str, np.ndarray]] = []
    sources: list[dict] = []
    pixel_size: float | None = None
    grid: dict | None = None

    if args.feature_tif is not None:
        tagged, size, meta = _read_feature_stack(args.feature_tif)
        fields.extend(tagged)
        pixel_size = size
        grid = meta
        for name, _array in tagged:
            sources.append({"path": str(args.feature_tif), "field": name, "from": "data_category"})

    if args.gravity_tif is not None:
        array, size, meta = _read_one(args.gravity_tif, args.gravity_band)
        fields.append(("gravity", array))
        sources.append(
            {"path": str(args.gravity_tif), "band": args.gravity_band, "field": "gravity"}
        )
        pixel_size, grid = _prefer(pixel_size, grid, size, meta, parser, args.gravity_tif)

    if args.mag_tif is not None:
        array, size, meta = _read_one(args.mag_tif, args.mag_band)
        fields.append(("mag", array))
        sources.append({"path": str(args.mag_tif), "band": args.mag_band, "field": "mag"})
        pixel_size, grid = _prefer(pixel_size, grid, size, meta, parser, args.mag_tif)

    if not fields:
        parser.error(
            "no gravity_data or magnetic_data bands found; pass --gravity-tif or --mag-tif"
        )
    assert pixel_size is not None and grid is not None
    return fields, sources, pixel_size, grid


def _prefer(current_size, current_grid, size, grid, parser, path: Path):
    if current_size is None:
        return size, grid
    if current_grid["height"] != grid["height"] or current_grid["width"] != grid["width"]:
        parser.error(f"{path} shape does not match the other input grids")
    return current_size, current_grid


def _read_feature_stack(path: Path):
    import rasterio

    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"feature stack not found: {path}")
    fields: list[tuple[str, np.ndarray]] = []
    with rasterio.open(path) as src:
        _require_grid(src, path)
        gravity_n = 0
        mag_n = 0
        for index in range(1, src.count + 1):
            category = src.tags(index).get("data_category", "")
            if category == _GRAVITY:
                gravity_n += 1
                name = "gravity" if gravity_n == 1 else f"gravity{gravity_n}"
            elif category == _MAGNETIC:
                mag_n += 1
                name = "mag" if mag_n == 1 else f"mag{mag_n}"
            else:
                continue
            fields.append((name, _band_array(src, index)))
        if not fields:
            raise SystemExit(
                f"{path} has no bands tagged {_GRAVITY} or {_MAGNETIC}. "
                "Pass --gravity-tif or --mag-tif."
            )
        size = _pixel_size(src)
        meta = _grid_meta(src)
    return fields, size, meta


def _read_one(path: Path, band: int):
    import rasterio

    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"raster not found: {path}")
    if band < 1:
        raise SystemExit("band numbers are 1-based and must be >= 1")
    with rasterio.open(path) as src:
        _require_grid(src, path)
        if band > src.count:
            raise SystemExit(f"{path} has {src.count} bands, cannot read band {band}")
        array = _band_array(src, band)
        return array, _pixel_size(src), _grid_meta(src)


def _band_array(src, band: int) -> np.ndarray:
    values = src.read(band, masked=True)
    array = np.asarray(values.filled(np.nan), dtype=np.float64)
    nodata = src.nodata
    if nodata is not None and np.isfinite(nodata):
        array = np.where(np.isclose(array, float(nodata)), np.nan, array)
    return array


def _require_grid(src, path: Path) -> None:
    if src.width <= 0 or src.height <= 0:
        raise SystemExit(f"{path} has an empty grid")
    if src.crs is None:
        raise SystemExit(f"{path} has no CRS")


def _pixel_size(src) -> float:
    transform = src.transform
    size_x = abs(float(transform.a))
    size_y = abs(float(transform.e))
    if size_x <= 0 or size_y <= 0:
        raise SystemExit("raster pixel size must be positive")
    return 0.5 * (size_x + size_y)


def _grid_meta(src) -> dict:
    epsg = src.crs.to_epsg()
    return {
        "crs": src.crs.to_string(),
        "epsg": int(epsg) if epsg else None,
        "height": int(src.height),
        "width": int(src.width),
        "transform": [float(value) for value in src.transform],
    }


if __name__ == "__main__":
    raise SystemExit(main())
