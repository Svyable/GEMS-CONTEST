"""Summarize 10 m USGS 3DEP terrain onto the 100 m GEMS grid.

Reads ``--template-tif`` for the exact CRS, affine transform, width, height,
and valid-data mask (band 1 nodata). Each template cell is split into
``--factor`` samples (default 10, so a 100 m GEMS cell becomes a 10×10 block
of ~10 m elevation). Scarp derivatives from ``gems.lidar_3dep`` are computed
with a halo and aggregated with max / p95 / std / mean so a 10–30 m fault
scarp is not washed out by the 100 m mean.

Elevation comes from either:

* the public USGS 3DEP ImageServer (best-available seamless DEM, 1/3
  arc-second ~10 m over the conterminous United States), requested in tiled
  ``exportImage`` chunks with retry, backoff, and a local tile cache, or
* ``--local-dem``, an existing GeoTIFF, which is the offline path.

USGS 3DEP data are in the public domain. The script writes a sidecar JSON
manifest (channel names, CRS, bbox, provenance) next to ``--output`` and does
not commit tiles. ``--dry-run`` prints the export plan and writes the manifest
without downloading or computing features.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from gems.lidar_3dep import (
    AGGREGATION_SPECS,
    DERIVATIVE_KEYS,
    THREEDDEP_EXPORT_URL,
    aggregate_10m_to_100m,
    build_3dep_export_url,
    compute_10m_scarp_derivatives,
    derivative_halo_px,
    iter_aligned_chunks,
    snap_chunk_size,
)

_NPY = ".npy"
_TIFF = {".tif", ".tiff"}
_TIFF_MAGIC = (b"II*\x00", b"MM\x00*")
_USER_AGENT = "GEMS-CONTEST/3dep-terrain (public-domain USGS 3DEP; research)"
_SERVICE_PAGE = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer"


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.factor <= 0:
        parser.error("--factor must be a positive integer")
    if args.chunk_size <= 0:
        parser.error("--chunk-size must be a positive integer")
    if args.max_retries <= 0:
        parser.error("--max-retries must be a positive integer")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")

    template = read_template(args.template_tif)
    pixel_size_m = _pixel_size_m(template, args.factor, args.pixel_size_m, parser)
    grid_h = template.height * args.factor
    grid_w = template.width * args.factor
    transform_10m = subdivide_transform(template.transform, args.factor)
    snapped = snap_chunk_size(args.chunk_size, args.factor)
    chunks = list(iter_aligned_chunks(grid_h, grid_w, snapped, args.factor))
    halo = derivative_halo_px(pixel_size_m)
    names = [name for _, _, name in AGGREGATION_SPECS]
    output = Path(args.output)
    sidecar = manifest_path(output)

    manifest = build_manifest(
        template=template,
        template_path=Path(args.template_tif),
        output=output,
        names=names,
        pixel_size_m=pixel_size_m,
        factor=args.factor,
        chunk_requested=args.chunk_size,
        chunk_snapped=snapped,
        halo_px=halo,
        n_chunks=len(chunks),
        local_dem=None if args.local_dem is None else Path(args.local_dem),
        access="dry-run" if args.dry_run else ("local-dem" if args.local_dem else "3dep-export"),
    )
    if args.dry_run:
        example = _example_export_url(template, transform_10m, chunks, halo, grid_h, grid_w)
        _write_json(sidecar, manifest)
        print(
            f"dry-run: template {template.height}x{template.width} "
            f"crs={manifest['crs']} bbox_wgs84={manifest['bbox_wgs84']} "
            f"chunks={len(chunks)} snapped_chunk={snapped} "
            f"pixel_size_m={pixel_size_m:g} factor={args.factor}"
        )
        print(f"export_example: {example}")
        print(f"manifest: {sidecar}")
        return 0

    if args.local_dem is None and not chunks:
        raise SystemExit("template grid is empty")

    sink = _open_sink(output, template, names)
    try:
        if args.local_dem is not None:
            dem_path = Path(args.local_dem)
            if not dem_path.is_file():
                raise SystemExit(f"local DEM not found: {dem_path}")
            rasterio = _rasterio()
            with rasterio.open(dem_path) as dem_src:
                _require_crs(dem_src, dem_path)
                _fill_chunks(
                    sink,
                    template,
                    chunks,
                    transform_10m=transform_10m,
                    pixel_size_m=pixel_size_m,
                    factor=args.factor,
                    halo=halo,
                    source=dem_src,
                    fetch=None,
                )
            source_label = f"local-dem:{dem_path}"
        else:
            tile_dir = Path(args.tile_dir)
            tile_dir.mkdir(parents=True, exist_ok=True)

            def fetch(url: str) -> Path:
                dest = tile_dir / f"3dep_{hashlib.sha256(url.encode('utf-8')).hexdigest()[:24]}.tif"
                return download_tiff(
                    url,
                    dest,
                    retries=args.max_retries,
                    timeout=args.timeout,
                )

            _fill_chunks(
                sink,
                template,
                chunks,
                transform_10m=transform_10m,
                pixel_size_m=pixel_size_m,
                factor=args.factor,
                halo=halo,
                source=None,
                fetch=fetch,
                template_sr=template.sr_token,
            )
            source_label = "3dep-export"
    finally:
        sink.close()

    manifest["provenance"]["retrieved_utc"] = datetime.now(UTC).isoformat()
    if args.local_dem is not None:
        manifest["provenance"]["local_dem_sha256"] = sha256_file(Path(args.local_dem))
    _write_json(sidecar, manifest)
    print(
        f"wrote {output} shape=({len(names)}, {template.height}, {template.width}) "
        f"dtype=float32 channels={len(names)} source={source_label}"
    )
    print(f"manifest: {sidecar}")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate 10 m USGS 3DEP scarp derivatives (slope, relief, profile and "
            "plan curvature, multi-azimuth hillshade, TPI, openness, structure-tensor "
            "coherence) onto the 100 m grid of a GEMS template GeoTIFF."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--template-tif",
        required=True,
        type=Path,
        help="GEMS 100 m GeoTIFF whose CRS, transform, shape, and band-1 nodata define the grid",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Output feature stack (.npy or .tif/.tiff). A .json manifest is written beside it",
    )
    parser.add_argument(
        "--local-dem",
        type=Path,
        default=None,
        help="Offline path: read this elevation GeoTIFF instead of calling the USGS 3DEP service",
    )
    parser.add_argument(
        "--tile-dir",
        type=Path,
        default=Path("data/external/usgs-3dep/tiles"),
        help="Cache directory for downloaded 3DEP export tiles",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=2048,
        help="Requested 10 m export size in pixels; snapped down to a multiple of --factor",
    )
    parser.add_argument(
        "--factor",
        type=int,
        default=10,
        help="Linear samples per template pixel (10 × 10 m = one 100 m GEMS cell)",
    )
    parser.add_argument(
        "--pixel-size-m",
        type=float,
        default=None,
        help="Ground size of one 10 m sample. Default: template resolution / factor",
    )
    parser.add_argument("--max-retries", type=int, default=5, help="USGS export attempts per tile")
    parser.add_argument(
        "--timeout", type=float, default=120.0, help="Per-attempt HTTP timeout in seconds"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write the manifest and print the 3DEP export plan without downloading or computing",
    )
    return parser


def read_template(path: Path):
    """Load grid geometry and the band-1 valid mask from a GeoTIFF."""
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"template not found: {path}")
    rasterio = _rasterio()
    from rasterio.warp import transform_bounds

    with rasterio.open(path) as src:
        _require_crs(src, path)
        if src.width <= 0 or src.height <= 0:
            raise SystemExit(f"template {path} has an empty grid")
        band = src.read(1, masked=True)
        values = np.asarray(band.filled(np.nan), dtype=np.float64)
        valid = np.isfinite(values)
        west, south, east, north = transform_bounds(
            src.crs, "EPSG:4326", *src.bounds, densify_pts=21
        )
        epsg = src.crs.to_epsg()
        sr_token = str(epsg) if epsg else src.crs.to_wkt()
        return TemplateGrid(
            crs=src.crs,
            transform=src.transform,
            width=int(src.width),
            height=int(src.height),
            valid=valid,
            bounds=(
                float(src.bounds.left),
                float(src.bounds.bottom),
                float(src.bounds.right),
                float(src.bounds.top),
            ),
            bbox_wgs84=(float(west), float(south), float(east), float(north)),
            crs_epsg=int(epsg) if epsg else None,
            sr_token=sr_token,
        )


class TemplateGrid:
    """Grid contract copied from the template GeoTIFF."""

    def __init__(
        self,
        *,
        crs,
        transform,
        width: int,
        height: int,
        valid: np.ndarray,
        bounds: tuple[float, float, float, float],
        bbox_wgs84: tuple[float, float, float, float],
        crs_epsg: int | None,
        sr_token: str,
    ) -> None:
        self.crs = crs
        self.transform = transform
        self.width = width
        self.height = height
        self.valid = valid
        self.bounds = bounds
        self.bbox_wgs84 = bbox_wgs84
        self.crs_epsg = crs_epsg
        self.sr_token = sr_token


def subdivide_transform(transform, factor: int):
    """Affine of the factor-times finer grid that shares the template origin."""
    from rasterio.transform import Affine

    return Affine(
        transform.a / factor,
        transform.b / factor,
        transform.c,
        transform.d / factor,
        transform.e / factor,
        transform.f,
    )


def manifest_path(output: Path) -> Path:
    """Sidecar JSON path for an ``.npy`` or GeoTIFF output."""
    return Path(output).with_suffix(".json")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_tiff(
    url: str,
    dest: Path,
    *,
    retries: int = 5,
    timeout: float = 120.0,
    opener=None,
    sleeper=time.sleep,
) -> Path:
    """Download one GeoTIFF, retrying with exponential backoff.

    A cached file whose first bytes are a TIFF header is reused. The response
    must be a TIFF (``II*`` or ``MM*``); JSON error bodies are retried. HTTP
    400 and 404 fail immediately. The write is atomic (``.part`` then replace).
    """
    if retries <= 0:
        raise ValueError("retries must be positive")
    dest = Path(dest)
    if dest.is_file() and _file_is_tiff(dest):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    fetch = opener if opener is not None else urllib.request.urlopen
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            with fetch(request, timeout=timeout) as response:
                status = getattr(response, "status", 200)
                if status >= 400:
                    raise urllib.error.HTTPError(
                        url, int(status), f"HTTP {status}", hdrs=None, fp=None
                    )
                payload = response.read()
            if not _bytes_are_tiff(payload):
                preview = payload[:180].decode("utf-8", errors="replace")
                raise TileFetchError(f"3DEP response was not a TIFF ({preview!r})")
            partial = dest.with_name(dest.name + ".part")
            partial.write_bytes(payload)
            os.replace(partial, dest)
            return dest
        except urllib.error.HTTPError as exc:
            if exc.code in {400, 404}:
                raise SystemExit(f"3DEP export rejected the request ({exc.code}): {url}") from exc
            last_error = exc
        except (urllib.error.URLError, TimeoutError, OSError, TileFetchError) as exc:
            last_error = exc
        if attempt + 1 < retries:
            sleeper(min(30.0, 2.0**attempt))
    raise SystemExit(f"3DEP export failed after {retries} attempts: {last_error}")


class TileFetchError(RuntimeError):
    """The elevation service returned a body that is not a TIFF."""


def build_manifest(
    *,
    template: TemplateGrid,
    template_path: Path,
    output: Path,
    names: list[str],
    pixel_size_m: float,
    factor: int,
    chunk_requested: int,
    chunk_snapped: int,
    halo_px: int,
    n_chunks: int,
    local_dem: Path | None,
    access: str,
) -> dict:
    """Sidecar describing channels, the GEMS grid, and USGS 3DEP provenance."""
    transform = template.transform
    return {
        "pipeline": "gems.lidar_3dep",
        "script": "scripts/fetch_3dep_10m_features.py",
        "channel_names": list(names),
        "channel_count": len(names),
        "derivative_keys": list(DERIVATIVE_KEYS),
        "aggregation": [
            {"source": source, "statistic": statistic, "channel": channel}
            for source, statistic, channel in AGGREGATION_SPECS
        ],
        "dtype": "float32",
        "crs": template.crs.to_string(),
        "crs_epsg": template.crs_epsg,
        "transform": [
            float(transform.a),
            float(transform.b),
            float(transform.c),
            float(transform.d),
            float(transform.e),
            float(transform.f),
        ],
        "width": template.width,
        "height": template.height,
        "resolution_m": [abs(float(transform.a)), abs(float(transform.e))],
        "bbox_native": list(template.bounds),
        "bbox_wgs84": list(template.bbox_wgs84),
        "source_pixel_size_m": pixel_size_m,
        "aggregation_factor": factor,
        "chunk_size_requested": chunk_requested,
        "chunk_size_snapped": chunk_snapped,
        "halo_px": halo_px,
        "n_chunks": n_chunks,
        "template": str(template_path),
        "template_sha256": sha256_file(template_path),
        "output": str(output),
        "nodata_policy": (
            "Non-finite 10 m samples are median-filled for filtering and written "
            "back to 0. Aggregated channels are finite float32. Template band-1 "
            "nodata cells are forced to 0. Empty blocks are 0."
        ),
        "provenance": {
            "provider": "U.S. Geological Survey",
            "dataset": "3D Elevation Program (3DEP)",
            "product": (
                "3DEPElevation ImageServer best-available seamless DEM "
                "(1/3 arc-second, about 10 m, where that is the posted resolution)"
            ),
            "service": _SERVICE_PAGE,
            "export": THREEDDEP_EXPORT_URL,
            "access": access,
            "local_dem": None if local_dem is None else str(local_dem),
            "license": (
                "Public domain. USGS 3DEP elevation data are works of the United "
                "States Government and may be used without restriction."
            ),
            "retrieved_utc": None,
        },
    }


def _fill_chunks(
    sink,
    template: TemplateGrid,
    chunks: list[tuple[int, int, int, int]],
    *,
    transform_10m,
    pixel_size_m: float,
    factor: int,
    halo: int,
    source,
    fetch,
    template_sr: str | None = None,
) -> None:
    rasterio = _rasterio()
    for index, (row0, row1, col0, col1) in enumerate(chunks, start=1):
        padded = _padded_window(transform_10m, row0, row1, col0, col1, halo)
        if source is not None:
            elevation = sample_elevation(
                source,
                padded.transform,
                template.crs,
                padded.height,
                padded.width,
            )
        else:
            url = build_3dep_export_url(
                padded.bounds,
                bbox_sr=template_sr or template.sr_token,
                image_sr=template_sr or template.sr_token,
                width=padded.width,
                height=padded.height,
            )
            path = fetch(url)
            with rasterio.open(path) as tile:
                elevation = read_exported_tile(
                    tile,
                    padded.transform,
                    template.crs,
                    padded.height,
                    padded.width,
                )
        derivatives = compute_10m_scarp_derivatives(elevation, pixel_size_m=pixel_size_m)
        cropped = {
            key: values[halo : halo + (row1 - row0), halo : halo + (col1 - col0)]
            for key, values in derivatives.items()
        }
        stack, _names = aggregate_10m_to_100m(cropped, factor=factor)
        cell_row0 = row0 // factor
        cell_col0 = col0 // factor
        cell_h = (row1 - row0) // factor
        cell_w = (col1 - col0) // factor
        if stack.shape != (len(AGGREGATION_SPECS), cell_h, cell_w):
            raise SystemExit(f"aggregated shape {stack.shape} does not match the template window")
        valid = template.valid[cell_row0 : cell_row0 + cell_h, cell_col0 : cell_col0 + cell_w]
        stack[:, ~valid] = 0.0
        sink.write(stack, cell_row0, cell_col0)
        print(
            f"chunk {index}/{len(chunks)} cells=({cell_row0}:{cell_row0 + cell_h}, "
            f"{cell_col0}:{cell_col0 + cell_w})"
        )


class _PaddedWindow:
    def __init__(
        self, transform, height: int, width: int, bounds: tuple[float, float, float, float]
    ) -> None:
        self.transform = transform
        self.height = height
        self.width = width
        self.bounds = bounds


def _padded_window(
    transform_10m, row0: int, row1: int, col0: int, col1: int, halo: int
) -> _PaddedWindow:
    from rasterio.transform import Affine

    origin_row = row0 - halo
    origin_col = col0 - halo
    height = (row1 - row0) + 2 * halo
    width = (col1 - col0) + 2 * halo
    window_transform = transform_10m * Affine.translation(origin_col, origin_row)
    left, top = window_transform * (0, 0)
    right, bottom = window_transform * (width, height)
    xmin, xmax = (left, right) if left <= right else (right, left)
    ymin, ymax = (bottom, top) if bottom <= top else (top, bottom)
    return _PaddedWindow(
        window_transform, height, width, (float(xmin), float(ymin), float(xmax), float(ymax))
    )


def sample_elevation(src, dest_transform, dest_crs, height: int, width: int) -> np.ndarray:
    """Sample one DEM band onto an exact 10 m window. Nodata becomes NaN.

    Windows that already sit on the source grid are read directly, including a
    boundless halo. Anything else is bilinearly reprojected into the window.
    """
    aligned = _aligned_pixel(src, dest_transform, dest_crs)
    if aligned is not None:
        return _read_aligned(src, aligned[0], aligned[1], height, width)
    rasterio = _rasterio()
    from rasterio.warp import Resampling, reproject

    dest = np.full((height, width), np.nan, dtype=np.float32)
    reproject(
        source=rasterio.band(src, 1),
        destination=dest,
        src_transform=src.transform,
        src_crs=src.crs,
        src_nodata=src.nodata,
        dst_transform=dest_transform,
        dst_crs=dest_crs,
        dst_nodata=np.nan,
        resampling=Resampling.bilinear,
    )
    return np.asarray(dest, dtype=np.float64)


def _aligned_pixel(src, dest_transform, dest_crs) -> tuple[int, int] | None:
    """Return the source ``(row, col)`` of the destination origin when grids match."""
    if src.crs is None or dest_crs is None or src.crs != dest_crs:
        return None
    src_transform = src.transform
    same_scale = np.allclose(
        [dest_transform.a, dest_transform.b, dest_transform.d, dest_transform.e],
        [src_transform.a, src_transform.b, src_transform.d, src_transform.e],
        atol=1e-6,
    )
    if not same_scale:
        return None
    col_f, row_f = (~src_transform) * (dest_transform.c, dest_transform.f)
    row_ok = np.isclose(row_f, round(row_f), atol=1e-4)
    col_ok = np.isclose(col_f, round(col_f), atol=1e-4)
    if not row_ok or not col_ok:
        return None
    return round(row_f), round(col_f)


def _read_aligned(src, row0: int, col0: int, height: int, width: int) -> np.ndarray:
    from rasterio.windows import Window

    nodata = src.nodata
    fill = np.nan if nodata is None or not np.isfinite(nodata) else nodata
    array = src.read(1, window=Window(col0, row0, width, height), boundless=True, fill_value=fill)
    values = np.asarray(array, dtype=np.float64)
    if nodata is not None and np.isfinite(nodata):
        values = np.where(values == float(nodata), np.nan, values)
    return values


def read_exported_tile(src, dest_transform, dest_crs, height: int, width: int) -> np.ndarray:
    """Read a cached exportImage GeoTIFF onto the requested window."""
    if src.crs is None:
        array = src.read(1).astype(np.float64)
        if array.shape != (height, width):
            raise SystemExit(
                f"3DEP tile has no CRS and shape {array.shape} != {(height, width)}; cannot place it on the template"
            )
        nodata = src.nodata
        if nodata is not None and np.isfinite(nodata):
            array = np.where(array == float(nodata), np.nan, array)
        return array
    return sample_elevation(src, dest_transform, dest_crs, height, width)


class _NpySink:
    def __init__(self, path: Path, shape: tuple[int, int, int]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._array = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=shape)
        self._array[:] = 0.0

    def write(self, stack: np.ndarray, row: int, col: int) -> None:
        _channels, height, width = stack.shape
        self._array[:, row : row + height, col : col + width] = stack
        self._array.flush()

    def close(self) -> None:
        self._array.flush()
        # Drop the memmap so readers on Windows-style locks (and tests) see the file.
        mmap = getattr(self._array, "_mmap", None)
        if mmap is not None:
            mmap.close()
        del self._array


class _TiffSink:
    def __init__(self, path: Path, template: TemplateGrid, names: list[str]) -> None:
        rasterio = _rasterio()

        path.parent.mkdir(parents=True, exist_ok=True)
        profile = {
            "driver": "GTiff",
            "height": template.height,
            "width": template.width,
            "count": len(names),
            "dtype": "float32",
            "crs": template.crs,
            "transform": template.transform,
            "nodata": None,
            "tiled": True,
            "compress": "deflate",
        }
        self._dst = rasterio.open(path, "w", **profile)
        for index, name in enumerate(names, start=1):
            self._dst.set_band_description(index, name)

    def write(self, stack: np.ndarray, row: int, col: int) -> None:
        from rasterio.windows import Window

        _channels, height, width = stack.shape
        self._dst.write(np.asarray(stack, dtype=np.float32), window=Window(col, row, width, height))

    def close(self) -> None:
        self._dst.close()


def _open_sink(path: Path, template: TemplateGrid, names: list[str]):
    suffix = path.suffix.lower()
    shape = (len(names), template.height, template.width)
    if suffix == _NPY:
        return _NpySink(path, shape)
    if suffix in _TIFF:
        return _TiffSink(path, template, names)
    raise SystemExit(f"unsupported output {path.name!r}; expected .npy, .tif, or .tiff")


def _pixel_size_m(template: TemplateGrid, factor: int, override: float | None, parser) -> float:
    transform = template.transform
    if abs(float(transform.b)) > 1e-3 or abs(float(transform.d)) > 1e-3:
        raise SystemExit("template transform is rotated or sheared; expected a north-up grid")
    res_x = abs(float(transform.a))
    res_y = abs(float(transform.e))
    if res_x == 0 or res_y == 0 or not np.isclose(res_x, res_y, rtol=1e-4, atol=1e-3):
        raise SystemExit(f"template pixels must be square and non-zero, got {res_x} x {res_y}")
    derived = res_x / float(factor)
    if override is None:
        return derived
    if not np.isfinite(override) or override <= 0:
        parser.error("--pixel-size-m must be a finite positive number")
    return float(override)


def _example_export_url(
    template, transform_10m, chunks, halo: int, grid_h: int, grid_w: int
) -> str:
    if chunks:
        row0, row1, col0, col1 = chunks[0]
    else:
        row0, row1, col0, col1 = 0, min(grid_h, 10), 0, min(grid_w, 10)
        if row1 <= row0 or col1 <= col0:
            row0, row1, col0, col1 = 0, 10, 0, 10
    padded = _padded_window(transform_10m, row0, row1, col0, col1, halo)
    return build_3dep_export_url(
        padded.bounds,
        bbox_sr=template.sr_token,
        image_sr=template.sr_token,
        width=padded.width,
        height=padded.height,
    )


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _require_crs(src, path: Path) -> None:
    if src.crs is None:
        raise SystemExit(f"{path} has no CRS")


def _rasterio():
    try:
        import rasterio
    except ImportError as exc:
        raise SystemExit("rasterio is required to read or write GeoTIFF grids") from exc
    return rasterio


def _bytes_are_tiff(payload: bytes) -> bool:
    return len(payload) >= 16 and payload[:4] in _TIFF_MAGIC


def _file_is_tiff(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            return _bytes_are_tiff(handle.read(16))
    except OSError:
        return False


if __name__ == "__main__":
    raise SystemExit(main())
