#!/usr/bin/env python3
"""Fetch Macrostrat fault lines and rasterize them on the GEMS 100 m grid.

The live fault geometries are carto vector tiles, not ``/api/v2/maps/lines``
(that route 404s) and not ``/geologic_units/map`` (polygons). Pass
``--local-geojson`` to rasterize a WGS84 LineString/MultiLineString file
with no network. Raw tiles are cached as GeoJSON under ``data/external/``
(gitignored) unless ``--cache`` points somewhere else.

The stack is ``(4, H, W)`` float32 in this order:

1. ``macrostrat_fault_all`` — 1 px Bresenham centerline
2. ``macrostrat_fault_novel`` — pixels strictly farther than ``--buffer-px``
   from ``--known-faults-tif`` (the public USGS/INGENIOUS label raster)
3. ``macrostrat_dist_decay`` — ``max(1 - dist/3, 0)``
4. ``macrostrat_novel_dist_decay`` — the same kernel on novel faults only

Build the known-fault mask from the full public label raster, not from one
CV fold. ``source_id`` 466 (NBMG-hosted Geologic Map of Nevada, no license
in Macrostrat's source list) is dropped unless ``--include-unlicensed-sources``
is set after an explicit clearance.

Examples
--------
    python scripts/fetch_macrostrat_faults.py \\
        --template-tif data/raw/example_submission.tif \\
        --known-faults-tif data/raw/existing_faults.tif \\
        --output outputs/macrostrat_faults.npy

    python scripts/fetch_macrostrat_faults.py \\
        --bbox=-119.6,37.3,-116.2,40.7 \\
        --local-geojson faults.geojson \\
        --output /tmp/macrostrat_faults.npy
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gems.macrostrat_faults import (
    CHANNEL_NAMES,
    DEFAULT_ZOOM,
    MACROSTRAT_ATTRIBUTION,
    MACROSTRAT_LICENSE,
    NBMG_UNCLEARED_SOURCE_IDS,
    GridSpec,
    endpoint_record,
    feature_collection,
    fetch_fault_geojson,
    grid_for_wgs84_bbox,
    iter_linestrings,
    load_local_features,
    project_lines,
    rasterize_fault_lines,
    stack_fault_channels,
    wgs84_bbox_for_grid,
    write_geojson,
)


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.template_tif is None and args.bbox is None:
        parser.error("provide --template-tif or --bbox")
    if args.buffer_px < 0:
        parser.error("--buffer-px must be >= 0")
    if args.resolution <= 0:
        parser.error("--resolution must be positive")
    output = Path(args.output)
    if output.suffix.lower() not in {".npy", ".tif", ".tiff"}:
        parser.error("--output must end in .npy, .tif, or .tiff")

    grid = _resolve_grid(args)
    query_bbox = _parse_bbox(args.bbox) if args.bbox else wgs84_bbox_for_grid(grid)
    excluded = _excluded_sources(args)
    line_type = None if args.all_line_types else args.line_type

    if args.local_geojson:
        features = load_local_features(
            args.local_geojson,
            line_type=line_type,
            exclude_source_ids=excluded,
        )
        collection = feature_collection(
            features,
            extra={
                "source": "local-geojson",
                "path": str(args.local_geojson),
                "line_type": line_type,
                "excluded_source_ids": sorted(excluded),
            },
        )
        n_tiles = None
        zoom = None
    else:
        print(MACROSTRAT_ATTRIBUTION, file=sys.stderr)

        def _progress(index: int, total: int, z: int, x: int, y: int) -> None:
            if index == 1 or index == total or index % 25 == 0:
                print(f"tile {index}/{total} {z}/{x}/{y}", file=sys.stderr)

        collection = fetch_fault_geojson(
            query_bbox,
            zoom=args.zoom,
            line_type=line_type,
            exclude_source_ids=excluded,
            timeout=args.timeout,
            max_tiles=args.max_tiles,
            progress=_progress,
        )
        features = collection["features"]
        n_tiles = collection["macrostrat"]["n_tiles"]
        zoom = args.zoom

    cache_path = _cache_path(args, query_bbox, args.zoom)
    if cache_path is not None:
        _warn_if_committable(cache_path)
        write_geojson(cache_path, collection)
        print(f"cache={cache_path}", file=sys.stderr)

    lines = list(iter_linestrings(features))
    projected = project_lines(lines, args.geometry_epsg, grid.epsg)
    known = _read_known(args.known_faults_tif, grid) if args.known_faults_tif else None
    channels = rasterize_fault_lines(
        projected,
        grid.transform,
        grid.shape,
        known_faults_mask=known,
        buffer_px=args.buffer_px,
    )
    stack = stack_fault_channels(channels)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() == ".npy":
        np.save(output, stack)
    else:
        _write_tif(output, stack, grid)
    manifest = _manifest(
        args=args,
        output=output,
        grid=grid,
        bbox=query_bbox,
        stack=stack,
        n_features=len(features),
        n_tiles=n_tiles,
        zoom=zoom,
        cache_path=cache_path,
        excluded=excluded,
        line_type=line_type,
    )
    manifest_path = output.with_suffix(".json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    counts = ", ".join(
        f"{name}={int((stack[i] > 0).sum())}" for i, name in enumerate(CHANNEL_NAMES)
    )
    print(f"output={output} manifest={manifest_path} shape={tuple(stack.shape)} {counts}")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Rasterize Macrostrat CC BY 4.0 geologic-map faults onto the GEMS grid.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--template-tif", type=Path, help="GEMS template grid (CRS, transform, shape)"
    )
    parser.add_argument(
        "--bbox",
        help=(
            "WGS84 query window min_lon,min_lat,max_lon,max_lat. "
            "Without --template-tif this also defines a 100 m UTM grid. "
            "Use --bbox=-120,37,-116,41 so a leading minus is not a flag."
        ),
    )
    parser.add_argument(
        "--known-faults-tif", type=Path, help="Aligned raster; values > 0 are known faults"
    )
    parser.add_argument(
        "--local-geojson", type=Path, help="Offline WGS84 LineString/MultiLineString GeoJSON"
    )
    parser.add_argument("--output", required=True, help="Feature stack .npy or 4-band .tif")
    parser.add_argument(
        "--cache",
        type=Path,
        help="GeoJSON cache path. Online fetches default to data/external/macrostrat/.",
    )
    parser.add_argument(
        "--zoom", type=int, default=DEFAULT_ZOOM, help="Carto tile zoom (default 11, ~60 m)"
    )
    parser.add_argument(
        "--buffer-px", type=float, default=1.0, help="Novel-fault exclusion radius in pixels"
    )
    parser.add_argument(
        "--resolution", type=float, default=100.0, help="Grid size in meters for --bbox only"
    )
    parser.add_argument(
        "--grid-epsg", type=int, help="Override the template or bbox grid EPSG code"
    )
    parser.add_argument(
        "--geometry-epsg",
        type=int,
        default=4326,
        help="CRS of --local-geojson coordinates (default WGS84)",
    )
    parser.add_argument(
        "--line-type", default="fault", help="Keep lines whose type contains this text"
    )
    parser.add_argument(
        "--all-line-types",
        action="store_true",
        help="Do not filter on the line type property",
    )
    parser.add_argument(
        "--exclude-source-id",
        type=int,
        action="append",
        default=[],
        help="Extra Macrostrat source_id to drop. Repeatable. 466 is always dropped by default.",
    )
    parser.add_argument(
        "--include-unlicensed-sources",
        action="store_true",
        help="Keep NBMG source_id 466. Requires explicit license clearance; default is to drop it.",
    )
    parser.add_argument("--max-tiles", type=int, default=4096)
    parser.add_argument("--timeout", type=float, default=60.0)
    return parser


def _resolve_grid(args: argparse.Namespace) -> GridSpec:
    if args.template_tif is not None:
        grid = _grid_from_template(args.template_tif, args.grid_epsg)
        return grid
    bbox = _parse_bbox(args.bbox)
    return grid_for_wgs84_bbox(bbox, resolution=args.resolution, epsg=args.grid_epsg)


def _grid_from_template(path: Path, grid_epsg: int | None) -> GridSpec:
    rasterio = _rasterio()
    with rasterio.open(path) as src:
        epsg = grid_epsg
        if epsg is None:
            if src.crs is None or src.crs.to_epsg() is None:
                raise SystemExit(f"{path} has no EPSG code; pass --grid-epsg")
            epsg = int(src.crs.to_epsg())
        transform = tuple(float(getattr(src.transform, name)) for name in "abcdef")
        return GridSpec(height=src.height, width=src.width, transform=transform, epsg=int(epsg))


def _read_known(path: Path, grid: GridSpec) -> np.ndarray:
    rasterio = _rasterio()
    with rasterio.open(path) as src:
        if (src.height, src.width) != grid.shape:
            raise SystemExit(
                f"known faults shape {(src.height, src.width)} != template {grid.shape}"
            )
        affine = tuple(float(getattr(src.transform, name)) for name in "abcdef")
        if not np.allclose(affine, grid.transform, rtol=0.0, atol=1e-4):
            raise SystemExit("known faults raster is not on the template grid")
        if src.crs is not None and src.crs.to_epsg() not in (None, grid.epsg):
            raise SystemExit(f"known faults EPSG:{src.crs.to_epsg()} != grid EPSG:{grid.epsg}")
        return src.read(1)


def _write_tif(path: Path, stack: np.ndarray, grid: GridSpec) -> None:
    rasterio = _rasterio()
    from rasterio.crs import CRS
    from rasterio.transform import Affine

    profile = {
        "driver": "GTiff",
        "height": grid.height,
        "width": grid.width,
        "count": int(stack.shape[0]),
        "dtype": "float32",
        "crs": CRS.from_epsg(grid.epsg),
        "transform": Affine(*grid.transform),
        "compress": "deflate",
        "tiled": True,
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(stack)
        for index, name in enumerate(CHANNEL_NAMES, start=1):
            dst.set_band_description(index, name)


def _rasterio():  # type: ignore[no-untyped-def]
    try:
        import rasterio
    except ImportError as exc:
        raise SystemExit("rasterio is required to read or write GeoTIFF grids") from exc
    return rasterio


def _parse_bbox(text: str) -> tuple[float, float, float, float]:
    parts = [piece.strip() for piece in text.split(",")]
    if len(parts) != 4:
        raise SystemExit("--bbox must be min_lon,min_lat,max_lon,max_lat")
    try:
        return tuple(float(piece) for piece in parts)  # type: ignore[return-value]
    except ValueError as exc:
        raise SystemExit(f"--bbox is not four numbers: {text}") from exc


def _excluded_sources(args: argparse.Namespace) -> frozenset[int]:
    excluded = set(args.exclude_source_id)
    if not args.include_unlicensed_sources:
        excluded.update(NBMG_UNCLEARED_SOURCE_IDS)
    return frozenset(excluded)


def _cache_path(
    args: argparse.Namespace, bbox: tuple[float, float, float, float], zoom: int
) -> Path | None:
    if args.cache is not None:
        return args.cache
    if args.local_geojson is not None:
        return None
    slug = (
        f"macrostrat_faults_z{zoom}_{bbox[0]:.4f}_{bbox[1]:.4f}_{bbox[2]:.4f}_{bbox[3]:.4f}.geojson"
    )
    return Path("data/external/macrostrat") / slug


def _warn_if_committable(path: Path) -> None:
    repo = Path(__file__).resolve().parents[1]
    try:
        relative = path.resolve().relative_to(repo.resolve())
    except ValueError:
        return
    if relative.parts[:2] == ("data", "external"):
        return
    print(
        f"warning: {path} is inside the repo and not under data/external/; do not commit it",
        file=sys.stderr,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest(
    *,
    args: argparse.Namespace,
    output: Path,
    grid: GridSpec,
    bbox: tuple[float, float, float, float],
    stack: np.ndarray,
    n_features: int,
    n_tiles: int | None,
    zoom: int | None,
    cache_path: Path | None,
    excluded: frozenset[int],
    line_type: str | None,
) -> dict:
    return {
        "created_utc": datetime.now(UTC).isoformat(),
        "command": sys.argv if args is not None else [],
        "channels": list(CHANNEL_NAMES),
        "dtype": "float32",
        "shape": list(stack.shape),
        "grid": {
            "epsg": grid.epsg,
            "height": grid.height,
            "width": grid.width,
            "transform": list(grid.transform),
            "resolution_m": grid.resolution_m,
        },
        "bbox_wgs84": list(bbox),
        "buffer_px": args.buffer_px,
        "decay_radius_px": 3.0,
        "geometry_epsg": args.geometry_epsg,
        "line_type": line_type,
        "zoom": zoom,
        "n_tiles": n_tiles,
        "n_features": n_features,
        "n_pixels": {name: int((stack[i] > 0).sum()) for i, name in enumerate(CHANNEL_NAMES)},
        "excluded_source_ids": sorted(excluded),
        "known_faults_tif": str(args.known_faults_tif) if args.known_faults_tif else None,
        "local_geojson": str(args.local_geojson) if args.local_geojson else None,
        "geojson_cache": str(cache_path) if cache_path else None,
        "geojson_sha256": _sha256(cache_path) if cache_path else None,
        "output_sha256": _sha256(output),
        "license": MACROSTRAT_LICENSE,
        "attribution": MACROSTRAT_ATTRIBUTION,
        "endpoint": endpoint_record(),
        "note": (
            "Feature prior only. Do not use these channels as labels. "
            "Novel pixels are Macrostrat faults farther than buffer_px from the known-fault mask."
        ),
    }


if __name__ == "__main__":
    raise SystemExit(main())
