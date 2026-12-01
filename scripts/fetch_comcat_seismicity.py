#!/usr/bin/env python3
"""Rasterize USGS ComCat seismicity onto the GEMS 100 m template grid.

Queries the public-domain FDSN event API over the template GeoTIFF's WGS84
bbox, or rasterizes ``--local-geojson`` with no network. Windows that would
exceed the 20,000-event cap are split by decade, then year, then month.
Responses are cached under ``data/external/comcat/`` (gitignored). The output
is a finite float32 ``(4, H, W)`` stack and a JSON manifest. Do not commit
the cache, the ``.npy``, or a GeoTIFF.

Examples
--------
    python scripts/fetch_comcat_seismicity.py \\
        --template-tif data/raw/example_submission.tif \\
        --start-date 1970-01-01 --min-mag 1.0 \\
        --output outputs/comcat_seismicity.npy

    python scripts/fetch_comcat_seismicity.py \\
        --template-tif data/raw/example_submission.tif \\
        --local-geojson tests/fixtures/comcat_sample.geojson \\
        --output outputs/comcat_seismicity.npy
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gems.seismicity_comcat import (
    CHANNEL_NAMES,
    COMCAT_ATTRIBUTION,
    COMCAT_DOI,
    COMCAT_ENDPOINT,
    COMCAT_LICENSE,
    DEFAULT_MIN_MAGNITUDE,
    DEFAULT_START,
    fetch_comcat_events,
    load_local_events,
    project_epicenters,
    rasterize_epicenters,
)

REPO = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = REPO / "data" / "external" / "comcat"


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.min_mag < 0:
        parser.error("--min-mag must be >= 0")
    for name in ("fine_sigma", "broad_sigma", "energy_sigma"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    output = Path(args.output)
    if output.suffix.lower() != ".npy":
        parser.error("--output must be a .npy path")

    grid = _read_template(args.template_tif)
    start = date.fromisoformat(args.start_date)
    if args.end_date:
        end = date.fromisoformat(args.end_date)
    else:
        end = datetime.now(UTC).date() + timedelta(days=1)
    if end <= start:
        parser.error("--end-date must be after --start-date")

    if args.local_geojson:
        events = load_local_events(args.local_geojson)
        source = {"access": "local-geojson", "path": str(args.local_geojson)}
        n_chunks = None
    elif args.dry_run:
        source = {"access": "dry-run", "endpoint": COMCAT_ENDPOINT}
        events = []
        n_chunks = None
    else:
        print(COMCAT_ATTRIBUTION, file=sys.stderr)
        cache = None if args.no_cache else Path(args.cache)
        events, _collection = fetch_comcat_events(
            grid["bbox_wgs84"],
            start,
            end,
            min_magnitude=args.min_mag,
            cache_dir=cache,
            retries=args.max_retries,
            timeout=args.timeout,
            event_type=None if args.all_event_types else "earthquake",
        )
        source = {
            "access": "usgs-comcat",
            "endpoint": COMCAT_ENDPOINT,
            "cache": None if cache is None else str(cache),
            "event_type": None if args.all_event_types else "earthquake",
        }
        n_chunks = _collection["comcat"]["n_chunks"]

    if args.dry_run and not args.local_geojson:
        stack = np.zeros((len(CHANNEL_NAMES), grid["height"], grid["width"]), dtype=np.float32)
    else:
        xy, magnitude = project_epicenters(events, grid["epsg"])
        stack = rasterize_epicenters(
            xy,
            magnitude,
            grid["transform"],
            (grid["height"], grid["width"]),
            valid_mask=grid["valid"],
            fine_sigma=args.fine_sigma,
            broad_sigma=args.broad_sigma,
            energy_sigma=args.energy_sigma,
        )
    if not np.all(np.isfinite(stack)):
        raise SystemExit("seismicity stack contains non-finite values")

    output.parent.mkdir(parents=True, exist_ok=True)
    if not args.dry_run:
        np.save(output, stack)
    manifest = {
        "schema_version": 1,
        "method": "usgs-comcat-kde-moment-coherence",
        "license": COMCAT_LICENSE,
        "attribution": COMCAT_ATTRIBUTION,
        "doi": COMCAT_DOI,
        "channels": list(CHANNEL_NAMES),
        "shape": list(stack.shape),
        "dtype": "float32",
        "finite": True,
        "sigmas_px": {
            "comcat_kde_fine": args.fine_sigma,
            "comcat_kde_broad": args.broad_sigma,
            "comcat_energy_log": args.energy_sigma,
        },
        "moment_formula": "10**(1.5*M + 9.1)",
        "n_events": 0 if args.dry_run and not args.local_geojson else len(events),
        "n_chunks": n_chunks,
        "start_date": start.isoformat(),
        "end_date_exclusive": end.isoformat(),
        "min_magnitude": args.min_mag,
        "bbox_wgs84": list(grid["bbox_wgs84"]),
        "crs": grid["crs"],
        "epsg": grid["epsg"],
        "template": str(args.template_tif),
        "source": source,
        "retrieved_utc": datetime.now(UTC).isoformat(),
        "output": str(output),
        "dry_run": bool(args.dry_run and not args.local_geojson),
    }
    manifest_path = output.with_suffix(".json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"output={output} manifest={manifest_path} shape={tuple(stack.shape)} "
        f"events={manifest['n_events']} dry_run={manifest['dry_run']}"
    )
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a 4-channel USGS ComCat seismicity prior on the GEMS template grid.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--template-tif", required=True, type=Path, help="GEMS template GeoTIFF")
    parser.add_argument("--output", required=True, help="Feature stack .npy (JSON manifest beside it)")
    parser.add_argument("--local-geojson", type=Path, help="Offline Point FeatureCollection")
    parser.add_argument(
        "--start-date",
        default=DEFAULT_START.isoformat(),
        help="Inclusive UTC start date (default 1970-01-01)",
    )
    parser.add_argument(
        "--end-date",
        default=None,
        help="Exclusive UTC end date (default: tomorrow, so today is included)",
    )
    parser.add_argument("--min-mag", type=float, default=DEFAULT_MIN_MAGNITUDE)
    parser.add_argument("--fine-sigma", type=float, default=5.0, help="Fine KDE sigma in pixels")
    parser.add_argument("--broad-sigma", type=float, default=20.0, help="Broad KDE sigma in pixels")
    parser.add_argument(
        "--energy-sigma", type=float, default=5.0, help="Moment-log smooth sigma in pixels"
    )
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE, help="GeoJSON/count cache directory")
    parser.add_argument("--no-cache", action="store_true", help="Do not read or write the local cache")
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument(
        "--all-event-types",
        action="store_true",
        help="Do not restrict the API query to eventtype=earthquake",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write the manifest and print the bbox without downloading or rasterizing",
    )
    return parser


def _read_template(path: Path) -> dict:
    import rasterio
    from rasterio.warp import transform_bounds

    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"template not found: {path}")
    with rasterio.open(path) as src:
        if src.crs is None:
            raise SystemExit(f"{path} has no CRS")
        epsg = src.crs.to_epsg()
        if epsg is None:
            raise SystemExit(f"{path} CRS has no EPSG code; ComCat events are projected by EPSG")
        band = src.read(1, masked=True)
        values = np.asarray(band.filled(np.nan), dtype=np.float64)
        valid = np.isfinite(values)
        if src.nodata is not None and np.isfinite(src.nodata):
            valid &= ~np.isclose(values, float(src.nodata))
        west, south, east, north = transform_bounds(src.crs, "EPSG:4326", *src.bounds, densify_pts=21)
        return {
            "crs": src.crs.to_string(),
            "epsg": int(epsg),
            "transform": src.transform,
            "height": int(src.height),
            "width": int(src.width),
            "valid": valid,
            "bbox_wgs84": (float(west), float(south), float(east), float(north)),
        }


if __name__ == "__main__":
    raise SystemExit(main())
