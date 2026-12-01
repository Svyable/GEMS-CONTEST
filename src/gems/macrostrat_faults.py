"""Macrostrat CC BY 4.0 geologic-map fault lines on the GEMS 100 m grid.

Verified against the live public services on 2026-12-01:

* ``GET https://macrostrat.org/api/v2`` reports license CC-BY 4.0 (API v2.6.0
  at ``/api/v2/meta``).
* ``GET https://macrostrat.org/api/v2/geologic_units/map`` returns map-unit
  **polygons** (lithology, ages, ``map_id``). It does not return fault lines.
* ``GET https://macrostrat.org/api/v2/maps/lines`` is HTTP 404
  (``Cannot GET /maps/lines``).
* Fault geometries are Mapbox vector tiles at
  ``https://tiles.macrostrat.org/carto/{z}/{x}/{y}.mvt`` (``application/x-protobuf``).
  The ``lines`` layer carries ``line_id``, ``source_id``, ``name``, ``descrip``,
  ``direction``, ``type``, and ``oriented``. Normalized ``type`` values include
  ``fault`` and ``thrust fault``.

The tile service states that the carto tiles are CC BY 4.0 and that each
feature's ``source_id`` should be cited via
``https://macrostrat.org/api/v2/defs/sources``. This module also ingests a
local GeoJSON ``LineString`` / ``MultiLineString`` file so the same rasterizer
runs with no network.

Binary channels are one-pixel Bresenham centerlines (no GDAL, no GEOS).
Distance channels are the GEMS triangular kernel ``max(1 - dist/3, 0)`` from
:func:`gems.metric.distance_weighted_tversky` (300 m on the 100 m grid).

``macrostrat_fault_novel`` keeps fault pixels whose Euclidean distance to
``known_faults_mask`` is **strictly greater** than ``buffer_px``. Pixels of a
trace that merely pass near a USGS/INGENIOUS Qfault are dropped; the rest of
that trace, and any trace outside the buffer, stay. Build the known mask from
the full public existing-fault raster. Do not rebuild it from one CV fold's
training labels, or withheld Qfault pixels would be marked novel.

Macrostrat ``source_id`` 466 (Geologic Map of Nevada, NBMG open-data URL, no
license in ``/defs/sources``) is excluded unless the caller opts in. No NBMG
dataset is fetched directly.
"""

from __future__ import annotations

import json
import math
import struct
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import distance_transform_edt

MACROSTRAT_API_ROOT = "https://macrostrat.org/api/v2"
MACROSTRAT_META_URL = "https://macrostrat.org/api/v2/meta"
MACROSTRAT_SOURCES_URL = "https://macrostrat.org/api/v2/defs/sources"
MACROSTRAT_TILE_URL = "https://tiles.macrostrat.org/carto/{z}/{x}/{y}.mvt"
MACROSTRAT_LINES_LAYER = "lines"
MACROSTRAT_LICENSE = "CC BY 4.0"
MACROSTRAT_API_VERSION_OBSERVED = "2.6.0"
MACROSTRAT_VERIFIED_ON = "2026-12-01"
MACROSTRAT_ATTRIBUTION = (
    "Macrostrat geologic map lines, University of Wisconsin-Madison "
    "(Peters, S.E. et al., https://macrostrat.org), CC BY 4.0. "
    "Cite Macrostrat and the original map for each feature source_id "
    f"({MACROSTRAT_SOURCES_URL})."
)
# Geologic Map of Nevada is listed with an NBMG open-data URL and no license.
NBMG_UNCLEARED_SOURCE_IDS: frozenset[int] = frozenset({466})
DEFAULT_ZOOM = 11
DECAY_RADIUS_PX = 3.0
CHANNEL_NAMES: tuple[str, ...] = (
    "macrostrat_fault_all",
    "macrostrat_fault_novel",
    "macrostrat_dist_decay",
    "macrostrat_novel_dist_decay",
)
USER_AGENT = "GEMS-CONTEST macrostrat-fault-fetcher/1.0 (CC-BY-4.0 attribution; research)"
_MERCATOR_MAX_LAT = 85.05112878
_WGS84_A = 6378137.0
_WGS84_F = 1.0 / 298.257223563
_UTM_K0 = 0.9996


@dataclass(frozen=True)
class GridSpec:
    """North-up (or general affine) raster the fault lines are burned onto."""

    height: int
    width: int
    transform: tuple[float, float, float, float, float, float]
    epsg: int

    @property
    def shape(self) -> tuple[int, int]:
        return (self.height, self.width)

    @property
    def resolution_m(self) -> float | None:
        a, b, _, d, e, _ = self.transform
        if b == 0.0 and d == 0.0 and math.isclose(abs(a), abs(e), rel_tol=0.0, abs_tol=1e-9):
            return abs(a)
        return None


def endpoint_record() -> dict[str, Any]:
    """Provenance block shared by the CLI manifest and the data ledger."""
    return {
        "license": MACROSTRAT_LICENSE,
        "attribution": MACROSTRAT_ATTRIBUTION,
        "api_root": MACROSTRAT_API_ROOT,
        "api_version_observed": MACROSTRAT_API_VERSION_OBSERVED,
        "verified_on": MACROSTRAT_VERIFIED_ON,
        "tile_url_template": MACROSTRAT_TILE_URL,
        "tile_layer": MACROSTRAT_LINES_LAYER,
        "sources_url": MACROSTRAT_SOURCES_URL,
        "checked": [
            {
                "url": f"{MACROSTRAT_API_ROOT}/geologic_units/map",
                "result": (
                    "HTTP 200, license CC-BY 4.0. Map-unit polygons "
                    "(map_id, lith, ages). Not fault lines."
                ),
            },
            {
                "url": f"{MACROSTRAT_API_ROOT}/maps/lines",
                "result": "HTTP 404 Cannot GET /maps/lines.",
            },
            {
                "url": MACROSTRAT_TILE_URL,
                "result": (
                    "HTTP 200 application/x-protobuf. Layers 'units' and 'lines'. "
                    "lines.type includes 'fault' and 'thrust fault'."
                ),
            },
        ],
        "excluded_nbmg_source_ids": sorted(NBMG_UNCLEARED_SOURCE_IDS),
    }


def iter_linestrings(geometries: Any) -> Iterator[list[tuple[float, float]]]:
    """Yield polylines from GeoJSON or from nested coordinate sequences.

    Accepts a FeatureCollection, Feature, LineString, MultiLineString,
    GeometryCollection, a list of those, or bare ``[[x, y], ...]`` / multi
    polylines. Coordinates are ``(x, y)`` in whatever CRS the caller will
    rasterize; this function does not reproject.
    """
    if geometries is None:
        return
    if isinstance(geometries, np.ndarray):
        yield from iter_linestrings(geometries.tolist())
        return
    if isinstance(geometries, dict):
        yield from _lines_from_mapping(geometries)
        return
    if isinstance(geometries, (str, bytes)):
        raise TypeError("geometries must be GeoJSON or coordinate sequences, not a string")
    if isinstance(geometries, Sequence):
        if len(geometries) == 0:
            return
        if _is_coord(geometries):
            raise ValueError("a single coordinate is not a fault line")
        if _is_coord(geometries[0]):
            line = _clean_vertices(geometries)
            if line:
                yield line
            return
        for item in geometries:
            yield from iter_linestrings(item)
        return
    raise TypeError(f"unsupported geometries type {type(geometries).__name__}")


def rasterize_fault_lines(
    geometries: Any,
    transform: Any,
    shape: tuple[int, int],
    known_faults_mask: np.ndarray | None = None,
    buffer_px: float = 1,
) -> dict[str, np.ndarray]:
    """Burn fault polylines onto a GEMS-aligned grid.

    Parameters
    ----------
    geometries:
        GeoJSON or coordinate sequences in the CRS of ``transform``
        (see :func:`iter_linestrings`).
    transform:
        Affine ``(a, b, c, d, e, f)`` or a rasterio ``Affine``, mapping
        ``(col, row) -> (x, y)``. Pixel ``(col, row)`` covers continuous
        coordinates ``[col, col+1) x [row, row+1)``.
    shape:
        ``(height, width)`` of the output grid.
    known_faults_mask:
        Same-shaped array. Finite values ``> 0`` are already-mapped faults
        (USGS Qfaults / the competition label raster). ``None`` means every
        Macrostrat fault pixel is novel.
    buffer_px:
        A Macrostrat pixel is novel only when its Euclidean distance to the
        nearest known-fault pixel is strictly greater than this radius.

    Returns
    -------
    dict
        ``macrostrat_fault_all``, ``macrostrat_fault_novel``,
        ``macrostrat_dist_decay``, and ``macrostrat_novel_dist_decay``,
        each ``float32`` of shape ``(height, width)``.
    """
    height, width = _shape_2d(shape)
    if buffer_px < 0:
        raise ValueError("buffer_px must be >= 0")
    affine = _as_affine(transform)
    mask = np.zeros((height, width), dtype=bool)
    for line in iter_linestrings(geometries):
        cols, rows = _map_to_pixel(
            np.asarray([p[0] for p in line], dtype=np.float64),
            np.asarray([p[1] for p in line], dtype=np.float64),
            affine,
        )
        for i in range(len(line) - 1):
            _draw_segment(mask, cols[i], rows[i], cols[i + 1], rows[i + 1])
        if len(line) == 1:
            _draw_segment(mask, cols[0], rows[0], cols[0], rows[0])

    fault_all = mask.astype(np.float32)
    known = _known_mask(known_faults_mask, (height, width))
    if known is None or not np.any(known):
        novel = fault_all.copy()
    else:
        dist_known = distance_transform_edt(~known)
        novel = fault_all.copy()
        novel[dist_known <= float(buffer_px)] = 0.0

    channels = {
        "macrostrat_fault_all": fault_all,
        "macrostrat_fault_novel": novel,
        "macrostrat_dist_decay": _distance_decay(fault_all),
        "macrostrat_novel_dist_decay": _distance_decay(novel),
    }
    return {name: np.ascontiguousarray(channels[name], dtype=np.float32) for name in CHANNEL_NAMES}


def stack_fault_channels(channels: dict[str, np.ndarray]) -> np.ndarray:
    """Stack the four channels into ``(4, H, W)`` float32."""
    missing = [name for name in CHANNEL_NAMES if name not in channels]
    if missing:
        raise KeyError(f"missing channels: {missing}")
    stacked = np.stack(
        [np.asarray(channels[name], dtype=np.float32) for name in CHANNEL_NAMES], axis=0
    )
    return np.ascontiguousarray(stacked, dtype=np.float32)


def normalize_features(data: Any) -> list[dict[str, Any]]:
    """Return GeoJSON Features whose geometry is a line."""
    features: list[dict[str, Any]] = []

    def visit(obj: Any, properties: dict[str, Any] | None = None) -> None:
        if isinstance(obj, list):
            for item in obj:
                visit(item, properties)
            return
        if not isinstance(obj, dict):
            return
        typ = obj.get("type")
        if typ == "FeatureCollection":
            for feat in obj.get("features") or []:
                visit(feat)
        elif typ == "Feature":
            props = dict(obj.get("properties") or {})
            visit(obj.get("geometry"), props)
        elif typ == "GeometryCollection":
            for geom in obj.get("geometries") or []:
                visit(geom, properties or {})
        elif typ in ("LineString", "MultiLineString"):
            features.append(
                {
                    "type": "Feature",
                    "properties": dict(properties or {}),
                    "geometry": {"type": typ, "coordinates": obj.get("coordinates")},
                }
            )

    visit(data)
    return features


def select_fault_features(
    features: Iterable[dict[str, Any]],
    *,
    line_type: str | None = "fault",
    exclude_source_ids: Iterable[int] = NBMG_UNCLEARED_SOURCE_IDS,
    drop_untyped: bool = False,
) -> list[dict[str, Any]]:
    """Keep fault lines and drop uncleared source ids.

    Features with no ``type`` property are kept when ``drop_untyped`` is false
    so a hand-built local GeoJSON of known fault traces still rasterizes.
    Online tiles always carry ``type`` and are filtered with ``drop_untyped``.
    """
    excluded = {int(sid) for sid in exclude_source_ids}
    needle = line_type.lower() if line_type else None
    kept: list[dict[str, Any]] = []
    for feature in features:
        props = feature.get("properties") or {}
        if needle is not None:
            typ = props.get("type")
            if typ is None:
                if drop_untyped:
                    continue
            elif needle not in str(typ).lower():
                continue
        sid = _optional_int(props.get("source_id"))
        if sid is not None and sid in excluded:
            continue
        kept.append(feature)
    return kept


def feature_collection(
    features: list[dict[str, Any]],
    *,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """GeoJSON FeatureCollection plus Macrostrat license metadata."""
    collection: dict[str, Any] = {
        "type": "FeatureCollection",
        "name": "macrostrat_faults",
        "license": MACROSTRAT_LICENSE,
        "attribution": MACROSTRAT_ATTRIBUTION,
        "features": features,
    }
    if extra:
        collection["macrostrat"] = extra
    return collection


def tiles_for_bbox(
    bbox: Sequence[float],
    zoom: int,
) -> list[tuple[int, int, int]]:
    """XYZ tiles that intersect a WGS84 ``(min_lon, min_lat, max_lon, max_lat)``."""
    min_lon, min_lat, max_lon, max_lat = _validate_bbox(bbox)
    if zoom < 0 or zoom > 22:
        raise ValueError("zoom must be in 0..22")
    n = 2**zoom
    x0 = _clamp_tile(_lon_to_xf(min_lon, n), n)
    x1 = _clamp_tile(_lon_to_xf(max_lon, n), n)
    y_north = _clamp_tile(_lat_to_yf(max_lat, n), n)
    y_south = _clamp_tile(_lat_to_yf(min_lat, n), n)
    tiles: list[tuple[int, int, int]] = []
    for y in range(min(y_north, y_south), max(y_north, y_south) + 1):
        for x in range(min(x0, x1), max(x0, x1) + 1):
            tiles.append((zoom, x, y))
    return tiles


def decode_mvt_line_features(
    tile: bytes,
    z: int,
    x: int,
    y: int,
    *,
    layer_name: str = MACROSTRAT_LINES_LAYER,
) -> list[dict[str, Any]]:
    """Decode a carto MVT tile into WGS84 GeoJSON line features."""
    if tile[:2] == b"\x1f\x8b":
        import gzip

        tile = gzip.decompress(tile)
    features: list[dict[str, Any]] = []
    for fn, wire, val in _parse_message(tile):
        if fn != 3 or wire != 2:
            continue
        features.extend(_decode_layer(val, z, x, y, layer_name))
    return features


def fetch_fault_geojson(
    bbox: Sequence[float],
    *,
    zoom: int = DEFAULT_ZOOM,
    line_type: str | None = "fault",
    exclude_source_ids: Iterable[int] = NBMG_UNCLEARED_SOURCE_IDS,
    timeout: float = 60.0,
    max_tiles: int = 4096,
    urlopen: Callable[..., Any] | None = None,
    progress: Callable[[int, int, int, int, int], None] | None = None,
) -> dict[str, Any]:
    """Tile ``bbox`` and return a WGS84 GeoJSON FeatureCollection of fault lines."""
    tiles = tiles_for_bbox(bbox, zoom)
    if len(tiles) > max_tiles:
        raise ValueError(
            f"bbox at zoom {zoom} needs {len(tiles)} tiles (limit {max_tiles}); "
            "lower --zoom or shrink the bbox"
        )
    excluded = frozenset(int(sid) for sid in exclude_source_ids)
    raw: list[dict[str, Any]] = []
    for index, (z, x, y) in enumerate(tiles, start=1):
        if progress:
            progress(index, len(tiles), z, x, y)
        blob = _fetch_tile_bytes(z, x, y, timeout=timeout, urlopen=urlopen)
        if not blob:
            continue
        raw.extend(decode_mvt_line_features(blob, z, x, y))
    features = select_fault_features(
        raw,
        line_type=line_type,
        exclude_source_ids=excluded,
        drop_untyped=True,
    )
    return feature_collection(
        features,
        extra={
            "endpoint": MACROSTRAT_TILE_URL,
            "layer": MACROSTRAT_LINES_LAYER,
            "zoom": zoom,
            "bbox_wgs84": [float(v) for v in _validate_bbox(bbox)],
            "line_type": line_type,
            "excluded_source_ids": sorted(excluded),
            "n_tiles": len(tiles),
            "verified_on": MACROSTRAT_VERIFIED_ON,
            "api_version_observed": MACROSTRAT_API_VERSION_OBSERVED,
        },
    )


def load_local_features(
    path: str | Path,
    *,
    line_type: str | None = "fault",
    exclude_source_ids: Iterable[int] = NBMG_UNCLEARED_SOURCE_IDS,
) -> list[dict[str, Any]]:
    """Load a local GeoJSON file and apply the fault / license filter."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return select_fault_features(
        normalize_features(data),
        line_type=line_type,
        exclude_source_ids=exclude_source_ids,
        drop_untyped=False,
    )


def utm_zone(lon: float) -> int:
    """Standard 6-degree UTM zone for a longitude. No Norway/Svalbard exceptions."""
    zone = math.floor((float(lon) + 180.0) / 6.0) + 1
    return min(60, max(1, zone))


def wgs84_to_utm(
    lon: Any,
    lat: Any,
    zone: int,
    *,
    northern: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """WGS84 lon/lat to UTM meters. NumPy fallback when pyproj is absent."""
    if not 1 <= int(zone) <= 60:
        raise ValueError("UTM zone must be in 1..60")
    lon_rad = np.radians(np.asarray(lon, dtype=np.float64))
    lat_rad = np.radians(np.asarray(lat, dtype=np.float64))
    a = _WGS84_A
    e2 = _WGS84_F * (2.0 - _WGS84_F)
    ep2 = e2 / (1.0 - e2)
    e4 = e2 * e2
    e6 = e4 * e2
    k0 = _UTM_K0
    lon0 = math.radians((int(zone) - 1) * 6 - 180 + 3)
    sin_lat = np.sin(lat_rad)
    cos_lat = np.cos(lat_rad)
    tan_lat = np.tan(lat_rad)
    n = a / np.sqrt(1.0 - e2 * sin_lat * sin_lat)
    t = tan_lat * tan_lat
    c = ep2 * cos_lat * cos_lat
    aa = (lon_rad - lon0) * cos_lat
    m = a * (
        (1.0 - e2 / 4.0 - 3.0 * e4 / 64.0 - 5.0 * e6 / 256.0) * lat_rad
        - (3.0 * e2 / 8.0 + 3.0 * e4 / 32.0 + 45.0 * e6 / 1024.0) * np.sin(2.0 * lat_rad)
        + (15.0 * e4 / 256.0 + 45.0 * e6 / 1024.0) * np.sin(4.0 * lat_rad)
        - (35.0 * e6 / 3072.0) * np.sin(6.0 * lat_rad)
    )
    easting = (
        k0
        * n
        * (
            aa
            + (1.0 - t + c) * aa**3 / 6.0
            + (5.0 - 18.0 * t + t * t + 72.0 * c - 58.0 * ep2) * aa**5 / 120.0
        )
        + 500000.0
    )
    northing = k0 * (
        m
        + n
        * tan_lat
        * (
            aa**2 / 2.0
            + (5.0 - t + 9.0 * c + 4.0 * c * c) * aa**4 / 24.0
            + (61.0 - 58.0 * t + t * t + 600.0 * c - 330.0 * ep2) * aa**6 / 720.0
        )
    )
    if not northern:
        northing = northing + 10_000_000.0
    return easting, northing


def utm_to_wgs84(
    easting: Any,
    northing: Any,
    zone: int,
    *,
    northern: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of :func:`wgs84_to_utm`."""
    if not 1 <= int(zone) <= 60:
        raise ValueError("UTM zone must be in 1..60")
    a = _WGS84_A
    e2 = _WGS84_F * (2.0 - _WGS84_F)
    ep2 = e2 / (1.0 - e2)
    e4 = e2 * e2
    e6 = e4 * e2
    k0 = _UTM_K0
    x = np.asarray(easting, dtype=np.float64) - 500000.0
    y = np.asarray(northing, dtype=np.float64)
    if not northern:
        y = y - 10_000_000.0
    m = y / k0
    mu = m / (a * (1.0 - e2 / 4.0 - 3.0 * e4 / 64.0 - 5.0 * e6 / 256.0))
    e1 = (1.0 - math.sqrt(1.0 - e2)) / (1.0 + math.sqrt(1.0 - e2))
    j1 = 1.5 * e1 - (27.0 / 32.0) * e1**3
    j2 = (21.0 / 16.0) * e1**2 - (55.0 / 32.0) * e1**4
    j3 = (151.0 / 96.0) * e1**3
    j4 = (1097.0 / 512.0) * e1**4
    fp = (
        mu
        + j1 * np.sin(2.0 * mu)
        + j2 * np.sin(4.0 * mu)
        + j3 * np.sin(6.0 * mu)
        + j4 * np.sin(8.0 * mu)
    )
    sin_fp = np.sin(fp)
    cos_fp = np.cos(fp)
    tan_fp = np.tan(fp)
    c1 = ep2 * cos_fp * cos_fp
    t1 = tan_fp * tan_fp
    n1 = a / np.sqrt(1.0 - e2 * sin_fp * sin_fp)
    r1 = a * (1.0 - e2) / (1.0 - e2 * sin_fp * sin_fp) ** 1.5
    d = x / (n1 * k0)
    lat = fp - (n1 * tan_fp / r1) * (
        d**2 / 2.0
        - (5.0 + 3.0 * t1 + 10.0 * c1 - 4.0 * c1 * c1 - 9.0 * ep2) * d**4 / 24.0
        + (61.0 + 90.0 * t1 + 298.0 * c1 + 45.0 * t1 * t1 - 252.0 * ep2 - 3.0 * c1 * c1)
        * d**6
        / 720.0
    )
    lon0 = math.radians((int(zone) - 1) * 6 - 180 + 3)
    lon = (
        lon0
        + (
            d
            - (1.0 + 2.0 * t1 + c1) * d**3 / 6.0
            + (5.0 - 2.0 * c1 + 28.0 * t1 - 3.0 * c1 * c1 + 8.0 * ep2 + 24.0 * t1 * t1)
            * d**5
            / 120.0
        )
        / cos_fp
    )
    return np.degrees(lon), np.degrees(lat)


def project_xy(
    x: Any,
    y: Any,
    src_epsg: int,
    dst_epsg: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Project coordinates. Uses pyproj when it is installed, else UTM/WGS84 NumPy."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    src = int(src_epsg)
    dst = int(dst_epsg)
    if src == dst:
        return xa.copy(), ya.copy()
    transformer = _pyproj_transformer(src, dst)
    if transformer is not None:
        out_x, out_y = transformer.transform(xa, ya)
        return np.asarray(out_x, dtype=np.float64), np.asarray(out_y, dtype=np.float64)
    return _project_numpy(xa, ya, src, dst)


def project_lines(
    lines: Sequence[Sequence[tuple[float, float]]],
    src_epsg: int,
    dst_epsg: int,
) -> list[list[tuple[float, float]]]:
    """Project every vertex. One transformer call for the whole set."""
    if not lines or int(src_epsg) == int(dst_epsg):
        return [[(float(x), float(y)) for x, y in line] for line in lines]
    spans = [len(line) for line in lines]
    xs = [x for line in lines for x, _ in line]
    ys = [y for line in lines for _, y in line]
    ex, ny = project_xy(xs, ys, src_epsg, dst_epsg)
    out: list[list[tuple[float, float]]] = []
    cursor = 0
    for count in spans:
        chunk_x = ex[cursor : cursor + count]
        chunk_y = ny[cursor : cursor + count]
        out.append(list(zip(chunk_x.tolist(), chunk_y.tolist(), strict=True)))
        cursor += count
    return out


def grid_for_wgs84_bbox(
    bbox: Sequence[float],
    *,
    resolution: float = 100.0,
    epsg: int | None = None,
) -> GridSpec:
    """100 m (by default) UTM grid covering a WGS84 bbox, snapped outward."""
    min_lon, min_lat, max_lon, max_lat = _validate_bbox(bbox)
    if resolution <= 0:
        raise ValueError("resolution must be positive")
    if epsg is None:
        zone = utm_zone(0.5 * (min_lon + max_lon))
        northern = 0.5 * (min_lat + max_lat) >= 0.0
        epsg = (32600 if northern else 32700) + zone
    samples = _perimeter(min_lon, min_lat, max_lon, max_lat, n=16)
    xs, ys = project_xy([p[0] for p in samples], [p[1] for p in samples], 4326, int(epsg))
    minx = math.floor(float(np.min(xs)) / resolution) * resolution
    miny = math.floor(float(np.min(ys)) / resolution) * resolution
    maxx = math.ceil(float(np.max(xs)) / resolution) * resolution
    maxy = math.ceil(float(np.max(ys)) / resolution) * resolution
    width = round((maxx - minx) / resolution)
    height = round((maxy - miny) / resolution)
    if width < 1 or height < 1:
        raise ValueError("bbox collapses to an empty grid")
    if height * width > 50_000_000:
        raise ValueError("grid exceeds 50 million pixels; shrink the bbox or coarsen resolution")
    transform = (resolution, 0.0, minx, 0.0, -resolution, maxy)
    return GridSpec(height=height, width=width, transform=transform, epsg=int(epsg))


def wgs84_bbox_for_grid(
    grid: GridSpec, *, samples_per_edge: int = 16
) -> tuple[float, float, float, float]:
    """Geographic bbox of a grid, sampling edges so a UTM rectangle is covered."""
    a, b, c, d, e, f = grid.transform
    cols = np.linspace(0.0, float(grid.width), samples_per_edge)
    rows = np.linspace(0.0, float(grid.height), samples_per_edge)
    edge_col: list[float] = []
    edge_row: list[float] = []
    for col in cols:
        edge_col.extend((col, col))
        edge_row.extend((0.0, float(grid.height)))
    for row in rows:
        edge_col.extend((0.0, float(grid.width)))
        edge_row.extend((row, row))
    col_a = np.asarray(edge_col, dtype=np.float64)
    row_a = np.asarray(edge_row, dtype=np.float64)
    x = a * col_a + b * row_a + c
    y = d * col_a + e * row_a + f
    if int(grid.epsg) == 4326:
        lon, lat = x, y
    else:
        lon, lat = project_xy(x, y, grid.epsg, 4326)
    return (float(np.min(lon)), float(np.min(lat)), float(np.max(lon)), float(np.max(lat)))


def write_geojson(path: str | Path, collection: dict[str, Any]) -> Path:
    """Write a compact GeoJSON cache and return its path."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(collection, separators=(",", ":")), encoding="utf-8")
    return dest


def _distance_decay(fault: np.ndarray) -> np.ndarray:
    """``max(1 - euclidean_px / 3, 0)``. Empty faults stay all zeros."""
    present = np.asarray(fault) > 0
    if not np.any(present):
        return np.zeros(fault.shape, dtype=np.float32)
    dist = distance_transform_edt(~present)
    decay = np.maximum(1.0 - dist / DECAY_RADIUS_PX, 0.0)
    return decay.astype(np.float32)


def _known_mask(mask: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray | None:
    if mask is None:
        return None
    arr = np.asarray(mask)
    if arr.shape != shape:
        raise ValueError(f"known_faults_mask shape {arr.shape} != grid {shape}")
    if np.issubdtype(arr.dtype, np.floating):
        finite = np.isfinite(arr)
    else:
        finite = np.ones(shape, dtype=bool)
    return (arr > 0) & finite


def _shape_2d(shape: tuple[int, int]) -> tuple[int, int]:
    if len(shape) != 2:
        raise ValueError("shape must be (height, width)")
    height, width = int(shape[0]), int(shape[1])
    if height < 1 or width < 1:
        raise ValueError("shape must be positive")
    return height, width


def _as_affine(transform: Any) -> tuple[float, float, float, float, float, float]:
    if hasattr(transform, "a") and hasattr(transform, "f"):
        values = tuple(float(getattr(transform, name)) for name in "abcdef")
    else:
        values = tuple(float(v) for v in transform)
    if len(values) != 6:
        raise ValueError("transform must be an affine (a, b, c, d, e, f)")
    a, b, _, d, e, _ = values
    if a * e - b * d == 0.0:
        raise ValueError("transform is singular")
    return values  # type: ignore[return-value]


def _map_to_pixel(
    x: np.ndarray,
    y: np.ndarray,
    affine: tuple[float, float, float, float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    a, b, c, d, e, f = affine
    det = a * e - b * d
    dx = x - c
    dy = y - f
    col = (e * dx - b * dy) / det
    row = (-d * dx + a * dy) / det
    return col, row


def _draw_segment(mask: np.ndarray, c0: float, r0: float, c1: float, r1: float) -> None:
    if not all(math.isfinite(v) for v in (c0, r0, c1, r1)):
        return
    height, width = mask.shape
    clipped = _clip_segment(c0, r0, c1, r1, 0.0, 0.0, width - 1e-9, height - 1e-9)
    if clipped is None:
        return
    x0, y0, x1, y1 = clipped
    _bresenham(math.floor(y0), math.floor(x0), math.floor(y1), math.floor(x1), mask)


def _clip_segment(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
) -> tuple[float, float, float, float] | None:
    """Liang-Barsky clip. Returns None when the segment misses the rectangle."""
    dx = x1 - x0
    dy = y1 - y0
    p = (-dx, dx, -dy, dy)
    q = (x0 - xmin, xmax - x0, y0 - ymin, ymax - y0)
    u1, u2 = 0.0, 1.0
    for pi, qi in zip(p, q, strict=True):
        if pi == 0.0:
            if qi < 0.0:
                return None
            continue
        t = qi / pi
        if pi < 0.0:
            if t > u2:
                return None
            u1 = max(u1, t)
        else:
            if t < u1:
                return None
            u2 = min(u2, t)
    if u1 > u2:
        return None
    return (x0 + u1 * dx, y0 + u1 * dy, x0 + u2 * dx, y0 + u2 * dy)


def _bresenham(r0: int, c0: int, r1: int, c1: int, mask: np.ndarray) -> None:
    """Integer Bresenham. ``dr`` is negative so the error tests match the standard form."""
    height, width = mask.shape
    dc = abs(c1 - c0)
    dr = -abs(r1 - r0)
    sc = 1 if c0 < c1 else -1
    sr = 1 if r0 < r1 else -1
    err = dc + dr
    for _ in range(dc - dr + 1):
        if 0 <= r0 < height and 0 <= c0 < width:
            mask[r0, c0] = True
        if c0 == c1 and r0 == r1:
            break
        doubled = 2 * err
        if doubled >= dr:
            err += dr
            c0 += sc
        if doubled <= dc:
            err += dc
            r0 += sr


def _lines_from_mapping(obj: dict[str, Any]) -> Iterator[list[tuple[float, float]]]:
    typ = obj.get("type")
    if typ == "FeatureCollection":
        for feature in obj.get("features") or []:
            yield from iter_linestrings(feature)
        return
    if typ == "Feature":
        yield from iter_linestrings(obj.get("geometry"))
        return
    if typ == "GeometryCollection":
        for geom in obj.get("geometries") or []:
            yield from iter_linestrings(geom)
        return
    if typ == "LineString":
        line = _clean_vertices(obj.get("coordinates") or [])
        if line:
            yield line
        return
    if typ == "MultiLineString":
        for part in obj.get("coordinates") or []:
            line = _clean_vertices(part)
            if line:
                yield line
        return
    if "coordinates" in obj:
        yield from iter_linestrings(obj.get("coordinates"))


def _clean_vertices(coords: Sequence[Any]) -> list[tuple[float, float]]:
    line: list[tuple[float, float]] = []
    for point in coords:
        if not _is_coord(point):
            continue
        x = float(point[0])
        y = float(point[1])
        if math.isfinite(x) and math.isfinite(y):
            line.append((x, y))
    return line


def _is_coord(value: Any) -> bool:
    return (
        isinstance(value, (list, tuple))
        and len(value) >= 2
        and isinstance(value[0], (int, float))
        and not isinstance(value[0], bool)
        and isinstance(value[1], (int, float))
        and not isinstance(value[1], bool)
    )


def _optional_int(value: Any) -> int | None:
    if value is None or value is False or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _validate_bbox(bbox: Sequence[float]) -> tuple[float, float, float, float]:
    if len(bbox) != 4:
        raise ValueError("bbox must be (min_lon, min_lat, max_lon, max_lat)")
    min_lon, min_lat, max_lon, max_lat = (float(v) for v in bbox)
    if not all(math.isfinite(v) for v in (min_lon, min_lat, max_lon, max_lat)):
        raise ValueError("bbox values must be finite")
    if min_lon >= max_lon or min_lat >= max_lat:
        raise ValueError("bbox min must be < max")
    if min_lon < -180.0 or max_lon > 180.0 or min_lat < -90.0 or max_lat > 90.0:
        raise ValueError("bbox is outside WGS84 lon/lat bounds")
    return min_lon, min_lat, max_lon, max_lat


def _perimeter(
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    n: int,
) -> list[tuple[float, float]]:
    lons = np.linspace(min_lon, max_lon, n)
    lats = np.linspace(min_lat, max_lat, n)
    points = [(float(lon), min_lat) for lon in lons]
    points.extend((float(lon), max_lat) for lon in lons)
    points.extend((min_lon, float(lat)) for lat in lats)
    points.extend((max_lon, float(lat)) for lat in lats)
    return points


def _lon_to_xf(lon: float, n: int) -> float:
    return (lon + 180.0) / 360.0 * n


def _lat_to_yf(lat: float, n: int) -> float:
    lat = min(max(lat, -_MERCATOR_MAX_LAT), _MERCATOR_MAX_LAT)
    lat_rad = math.radians(lat)
    merc = math.asinh(math.tan(lat_rad))
    return (1.0 - merc / math.pi) / 2.0 * n


def _clamp_tile(index: float, n: int) -> int:
    """XYZ index containing ``index``. Tile ``i`` covers the half-open interval ``[i, i+1)``."""
    if index <= 0.0:
        return 0
    if index >= n:
        return n - 1
    return min(n - 1, math.floor(index))


def _fetch_tile_bytes(
    z: int,
    x: int,
    y: int,
    *,
    timeout: float,
    urlopen: Callable[..., Any] | None,
) -> bytes:
    url = MACROSTRAT_TILE_URL.format(z=z, x=x, y=y)
    request = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "application/x-protobuf"},
    )
    opener = urlopen or urllib.request.urlopen
    delay = 0.4
    last: Exception | None = None
    for attempt in range(3):
        try:
            with opener(request, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if exc.code in (204, 404):
                return b""
            last = exc
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 2:
                raise
        except urllib.error.URLError as exc:
            last = exc
            if attempt == 2:
                raise
        time.sleep(delay)
        delay *= 2
    if last:
        raise last
    return b""


def _pyproj_transformer(src_epsg: int, dst_epsg: int) -> Any | None:
    try:
        from pyproj import Transformer
    except ImportError:
        return None
    return Transformer.from_crs(src_epsg, dst_epsg, always_xy=True)


def _project_numpy(
    x: np.ndarray,
    y: np.ndarray,
    src: int,
    dst: int,
) -> tuple[np.ndarray, np.ndarray]:
    if src == 4326 and _is_utm_epsg(dst):
        zone, northern = _utm_parts(dst)
        return wgs84_to_utm(x, y, zone, northern=northern)
    if dst == 4326 and _is_utm_epsg(src):
        zone, northern = _utm_parts(src)
        return utm_to_wgs84(x, y, zone, northern=northern)
    raise RuntimeError(
        f"cannot project EPSG:{src} to EPSG:{dst} without pyproj; "
        "the NumPy fallback covers WGS84 and UTM only"
    )


def _is_utm_epsg(code: int) -> bool:
    return 32601 <= code <= 32660 or 32701 <= code <= 32760


def _utm_parts(code: int) -> tuple[int, bool]:
    if 32601 <= code <= 32660:
        return code - 32600, True
    if 32701 <= code <= 32760:
        return code - 32700, False
    raise ValueError(f"EPSG:{code} is not a WGS84 UTM code")


def _decode_layer(
    blob: bytes,
    z: int,
    x: int,
    y: int,
    layer_name: str,
) -> list[dict[str, Any]]:
    name = None
    extent = 4096
    keys: list[str] = []
    values: list[Any] = []
    raw_features: list[bytes] = []
    for fn, wire, val in _parse_message(blob):
        if fn == 1 and wire == 2:
            name = val.decode()
        elif fn == 5 and wire == 0:
            extent = int(val)
        elif fn == 3 and wire == 2:
            keys.append(val.decode())
        elif fn == 4 and wire == 2:
            values.append(_decode_value(val))
        elif fn == 2 and wire == 2:
            raw_features.append(val)
    if name != layer_name or extent <= 0:
        return []
    features: list[dict[str, Any]] = []
    for raw in raw_features:
        feature = _decode_feature(raw, keys, values, z, x, y, extent)
        if feature is not None:
            features.append(feature)
    return features


def _decode_feature(
    blob: bytes,
    keys: list[str],
    values: list[Any],
    z: int,
    x: int,
    y: int,
    extent: int,
) -> dict[str, Any] | None:
    tags: list[int] = []
    geom: list[int] = []
    gtype = 2
    fid = None
    for fn, wire, val in _parse_message(blob):
        if fn == 1 and wire == 0:
            fid = int(val)
        elif fn == 2 and wire == 2:
            tags.extend(_packed_varints(val))
        elif fn == 2 and wire == 0:
            tags.append(int(val))
        elif fn == 3 and wire == 0:
            gtype = int(val)
        elif fn == 4 and wire == 2:
            geom.extend(_packed_varints(val))
        elif fn == 4 and wire == 0:
            geom.append(int(val))
    if gtype not in (0, 2):
        return None
    if len(tags) % 2 != 0:
        raise ValueError("MVT feature has an odd number of tags")
    props: dict[str, Any] = {"tile": f"{z}/{x}/{y}"}
    for key_i, value_i in zip(tags[0::2], tags[1::2], strict=True):
        if key_i < 0 or key_i >= len(keys) or value_i < 0 or value_i >= len(values):
            raise ValueError("MVT tag index is outside the layer dictionary")
        props[keys[key_i]] = values[value_i]
    if fid is not None and "line_id" not in props:
        props["line_id"] = fid
    parts = _commands_to_lonlat(geom, z, x, y, extent)
    if not parts:
        return None
    if len(parts) == 1:
        geometry: dict[str, Any] = {"type": "LineString", "coordinates": parts[0]}
    else:
        geometry = {"type": "MultiLineString", "coordinates": parts}
    feature: dict[str, Any] = {"type": "Feature", "properties": props, "geometry": geometry}
    line_id = props.get("line_id")
    if isinstance(line_id, int):
        feature["id"] = line_id
    return feature


def _commands_to_lonlat(
    geom: list[int],
    z: int,
    x: int,
    y: int,
    extent: int,
) -> list[list[list[float]]]:
    lines = _decode_commands(geom)
    n = float(2**z)
    parts: list[list[list[float]]] = []
    for line in lines:
        coords: list[list[float]] = []
        for px, py in line:
            gx = (x + px / extent) / n
            gy = (y + py / extent) / n
            lon = gx * 360.0 - 180.0
            lat = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * gy))))
            rounded = [round(lon, 7), round(lat, 7)]
            if not coords or coords[-1] != rounded:
                coords.append(rounded)
        if len(coords) >= 2:
            parts.append(coords)
    return parts


def _decode_commands(geom: list[int]) -> list[list[tuple[int, int]]]:
    i = 0
    x = 0
    y = 0
    lines: list[list[tuple[int, int]]] = []
    current: list[tuple[int, int]] = []
    n = len(geom)
    while i < n:
        cmd = geom[i]
        i += 1
        cmd_id = cmd & 0x7
        count = cmd >> 3
        if count < 0:
            raise ValueError("negative MVT command count")
        if cmd_id == 1:
            if len(current) >= 2:
                lines.append(current)
            points: list[tuple[int, int]] = []
            for _ in range(count):
                if i + 1 >= n:
                    raise ValueError("truncated MVT MoveTo")
                x += _zigzag_decode(geom[i])
                i += 1
                y += _zigzag_decode(geom[i])
                i += 1
                points.append((x, y))
            current = points[-1:] if count > 1 and points else points
        elif cmd_id == 2:
            for _ in range(count):
                if i + 1 >= n:
                    raise ValueError("truncated MVT LineTo")
                x += _zigzag_decode(geom[i])
                i += 1
                y += _zigzag_decode(geom[i])
                i += 1
                current.append((x, y))
        elif cmd_id == 7:
            continue
        else:
            raise ValueError(f"unknown MVT command {cmd_id}")
    if len(current) >= 2:
        lines.append(current)
    return lines


def _decode_value(blob: bytes) -> Any:
    result: Any = None
    for fn, wire, val in _parse_message(blob):
        if fn == 1 and wire == 2:
            result = val.decode()
        elif (fn == 2 and wire == 5) or (fn == 3 and wire == 1):
            result = float(val)
        elif fn == 4 and wire == 0:
            result = _as_int64(int(val))
        elif fn == 5 and wire == 0:
            result = int(val)
        elif fn == 6 and wire == 0:
            result = _zigzag_decode(int(val))
        elif fn == 7 and wire == 0:
            result = bool(val)
    return result


def _parse_message(buf: bytes) -> Iterator[tuple[int, int, Any]]:
    i = 0
    n = len(buf)
    while i < n:
        key, i = _read_varint(buf, i)
        fn, wire = key >> 3, key & 0x7
        if wire == 0:
            val, i = _read_varint(buf, i)
            yield fn, wire, val
        elif wire == 1:
            if i + 8 > n:
                raise ValueError("truncated protobuf fixed64")
            yield fn, wire, struct.unpack_from("<d", buf, i)[0]
            i += 8
        elif wire == 2:
            length, i = _read_varint(buf, i)
            if i + length > n:
                raise ValueError("truncated protobuf length-delimited field")
            yield fn, wire, buf[i : i + length]
            i += length
        elif wire == 5:
            if i + 4 > n:
                raise ValueError("truncated protobuf fixed32")
            yield fn, wire, struct.unpack_from("<f", buf, i)[0]
            i += 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wire}")


def _packed_varints(blob: bytes) -> list[int]:
    out: list[int] = []
    i = 0
    while i < len(blob):
        val, i = _read_varint(blob, i)
        out.append(val)
    return out


def _read_varint(buf: bytes, i: int) -> tuple[int, int]:
    shift = 0
    value = 0
    n = len(buf)
    while i < n and shift <= 63:
        byte = buf[i]
        i += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, i
        shift += 7
    raise ValueError("truncated or overlong protobuf varint")


def _zigzag_decode(value: int) -> int:
    return (value >> 1) ^ -(value & 1)


def _as_int64(value: int) -> int:
    value &= (1 << 64) - 1
    if value >= (1 << 63):
        value -= 1 << 64
    return value
