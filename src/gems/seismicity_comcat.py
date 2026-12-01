"""USGS ComCat microseismicity density on the GEMS 100 m grid.

The ANSS Comprehensive Earthquake Catalog (ComCat) is a public-domain U.S.
Geological Survey product (17 USC §105; DOI 10.5066/F7MS3QZH). Epicenter
density and seismic-moment release are feature priors for active corridors
such as the Walker Lane and the Central Nevada Seismic Belt (Segall &
Bürgmann and later geodetic/seismicity work). They are not fault labels and
they are not a submission.

The FDSN event endpoint

    https://earthquake.usgs.gov/fdsnws/event/1/query?format=geojson

caps a response at 20,000 events. :func:`plan_time_chunks` splits the requested
window on decade, then year, then month boundaries until each piece is under
that cap. Pass a local GeoJSON ``FeatureCollection`` of Point epicenters to
rasterize with no network.

The raster is a finite float32 stack aligned to the template grid:

1. ``comcat_kde_fine`` — Gaussian smooth (default σ = 5 px = 500 m) of ``log1p(count)``.
2. ``comcat_kde_broad`` — the same counts at σ = 20 px = 2 km.
3. ``comcat_energy_log`` — Gaussian-smoothed ``log10`` of seismic moment
   ``10 ** (1.5 M + 9.1)`` (Hanks & Kanamori), summed per pixel.
4. ``comcat_coherence`` — structure-tensor coherence of the fine KDE, high
   where epicenters line up.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter

from gems.lineament_features import compute_structure_tensor_coherence
from gems.macrostrat_faults import project_xy

COMCAT_ENDPOINT = "https://earthquake.usgs.gov/fdsnws/event/1/query"
COMCAT_CATALOG_URL = "https://earthquake.usgs.gov/earthquakes/search/"
COMCAT_DOI = "https://doi.org/10.5066/F7MS3QZH"
COMCAT_LICENSE = (
    "Public domain. USGS-authored or produced earthquake catalogs are "
    "U.S. Government work, 17 USC §105."
)
COMCAT_ATTRIBUTION = (
    "U.S. Geological Survey, Earthquake Hazards Program, Advanced National "
    "Seismic System (ANSS) Comprehensive Earthquake Catalog (ComCat). "
    f"{COMCAT_DOI}"
)
MAX_COMCAT_EVENTS = 20_000
DEFAULT_MIN_MAGNITUDE = 1.0
DEFAULT_START = date(1970, 1, 1)
FINE_SIGMA_PX = 5.0
BROAD_SIGMA_PX = 20.0
ENERGY_SIGMA_PX = 5.0
USER_AGENT = "GEMS-CONTEST/comcat (public-domain USGS ComCat; research)"

CHANNEL_NAMES: tuple[str, ...] = (
    "comcat_kde_fine",
    "comcat_kde_broad",
    "comcat_energy_log",
    "comcat_coherence",
)


@dataclass(frozen=True)
class Earthquake:
    """One epicenter. Coordinates are WGS84 degrees. Magnitude is a float."""

    longitude: float
    latitude: float
    magnitude: float
    event_id: str | None = None
    time: str | None = None


def seismic_moment(magnitude: np.ndarray | float) -> np.ndarray:
    """Hanks–Kanamori seismic moment in N·m, ``10 ** (1.5 M + 9.1)``."""
    mag = np.asarray(magnitude, dtype=np.float64)
    return np.power(10.0, 1.5 * mag + 9.1)


def events_from_geojson(payload: dict[str, Any]) -> list[Earthquake]:
    """Read Point features. Missing coordinates or a non-finite magnitude are skipped."""
    if payload.get("type") == "FeatureCollection":
        features = payload.get("features") or []
    elif isinstance(payload.get("features"), list):
        features = payload["features"]
    else:
        raise ValueError("GeoJSON must be a FeatureCollection of Point epicenters")
    events: list[Earthquake] = []
    for feature in features:
        if not isinstance(feature, dict):
            continue
        geometry = feature.get("geometry") or {}
        if geometry.get("type") != "Point":
            continue
        coordinates = geometry.get("coordinates") or []
        if len(coordinates) < 2:
            continue
        lon = float(coordinates[0])
        lat = float(coordinates[1])
        properties = feature.get("properties") or {}
        raw_mag = properties.get("mag", properties.get("magnitude"))
        if raw_mag is None:
            continue
        mag = float(raw_mag)
        if not np.isfinite(lon) or not np.isfinite(lat) or not np.isfinite(mag):
            continue
        event_id = properties.get("id") or feature.get("id")
        event_time = properties.get("time")
        events.append(
            Earthquake(
                longitude=lon,
                latitude=lat,
                magnitude=mag,
                event_id=None if event_id is None else str(event_id),
                time=None if event_time is None else str(event_time),
            )
        )
    return events


def dedupe_events(events: list[Earthquake]) -> list[Earthquake]:
    """Drop boundary duplicates created when adjacent time chunks share an instant."""
    seen: set[tuple] = set()
    unique: list[Earthquake] = []
    for event in events:
        if event.event_id:
            key: tuple = ("id", event.event_id)
        else:
            key = (
                "xy",
                event.time,
                round(event.longitude, 5),
                round(event.latitude, 5),
                round(event.magnitude, 3),
            )
        if key in seen:
            continue
        seen.add(key)
        unique.append(event)
    return unique


def load_local_events(path: str | Path) -> list[Earthquake]:
    """Read a GeoJSON file of epicenters. No network."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return events_from_geojson(payload)


def project_epicenters(
    events: list[Earthquake],
    dst_epsg: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Project WGS84 epicenters to ``dst_epsg``. Returns ``(xy, magnitude)``.

    ``xy`` has shape ``(N, 2)`` in map units. An empty catalog returns empty arrays.
    """
    if not events:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    lon = np.array([event.longitude for event in events], dtype=np.float64)
    lat = np.array([event.latitude for event in events], dtype=np.float64)
    mag = np.array([event.magnitude for event in events], dtype=np.float64)
    x, y = project_xy(lon, lat, 4326, int(dst_epsg))
    return np.column_stack([x, y]), mag


def _affine_coefficients(transform: Any) -> tuple[float, float, float, float, float, float]:
    if hasattr(transform, "a"):
        return (
            float(transform.a),
            float(transform.b),
            float(transform.c),
            float(transform.d),
            float(transform.e),
            float(transform.f),
        )
    values = tuple(float(value) for value in transform)
    if len(values) != 6:
        raise ValueError("transform must provide six affine coefficients")
    return values[0], values[1], values[2], values[3], values[4], values[5]


def world_to_rowcol(
    transform: Any,
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Inverse-affine map from map coordinates to fractional row, col."""
    a, b, c, d, e, f = _affine_coefficients(transform)
    det = a * e - b * d
    if det == 0.0:
        raise ValueError("transform is singular")
    xx = np.asarray(x, dtype=np.float64) - c
    yy = np.asarray(y, dtype=np.float64) - f
    col = (e * xx - b * yy) / det
    row = (-d * xx + a * yy) / det
    return row, col


def rasterize_epicenters(
    xy: np.ndarray,
    magnitude: np.ndarray,
    transform: Any,
    shape: tuple[int, int],
    *,
    valid_mask: np.ndarray | None = None,
    fine_sigma: float = FINE_SIGMA_PX,
    broad_sigma: float = BROAD_SIGMA_PX,
    energy_sigma: float = ENERGY_SIGMA_PX,
) -> np.ndarray:
    """Rasterize map-unit epicenters to the 4-channel finite float32 stack.

    ``xy`` is ``(N, 2)`` easting/northing (or lon/lat when the grid is
    geographic) and ``magnitude`` is ``(N,)``. Events that fall outside the
    grid, or outside ``valid_mask``, are dropped.
    """
    height, width = int(shape[0]), int(shape[1])
    if height < 1 or width < 1:
        raise ValueError("grid shape must be positive")
    for sigma, name in (
        (fine_sigma, "fine_sigma"),
        (broad_sigma, "broad_sigma"),
        (energy_sigma, "energy_sigma"),
    ):
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError(f"{name} must be finite and positive")
    points = np.asarray(xy, dtype=np.float64)
    mags = np.asarray(magnitude, dtype=np.float64)
    if points.size == 0:
        points = np.zeros((0, 2), dtype=np.float64)
        mags = np.zeros((0,), dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("xy must have shape (N, 2)")
    if mags.shape != (points.shape[0],):
        raise ValueError("magnitude must have one value per epicenter")
    if valid_mask is None:
        valid = np.ones((height, width), dtype=bool)
    else:
        valid = np.asarray(valid_mask, dtype=bool)
        if valid.shape != (height, width):
            raise ValueError("valid_mask must match the grid shape")

    counts = np.zeros((height, width), dtype=np.float64)
    moment = np.zeros((height, width), dtype=np.float64)
    if points.shape[0]:
        finite = np.isfinite(points).all(axis=1) & np.isfinite(mags)
        row_f, col_f = world_to_rowcol(transform, points[finite, 0], points[finite, 1])
        row = np.floor(row_f).astype(np.int64)
        col = np.floor(col_f).astype(np.int64)
        inside = (row >= 0) & (row < height) & (col >= 0) & (col < width)
        row = row[inside]
        col = col[inside]
        used = mags[finite][inside]
        if row.size:
            on_valid = valid[row, col]
            row = row[on_valid]
            col = col[on_valid]
            used = used[on_valid]
        if row.size:
            np.add.at(counts, (row, col), 1.0)
            np.add.at(moment, (row, col), seismic_moment(used))

    log_counts = np.log1p(counts)
    kde_fine = gaussian_filter(log_counts, sigma=float(fine_sigma), mode="nearest")
    kde_broad = gaussian_filter(log_counts, sigma=float(broad_sigma), mode="nearest")
    log_moment = np.zeros_like(moment)
    positive = moment > 0.0
    log_moment[positive] = np.log10(moment[positive])
    energy = gaussian_filter(log_moment, sigma=float(energy_sigma), mode="nearest")
    coherence = compute_structure_tensor_coherence(kde_fine.astype(np.float32))["coherence"]
    stack = np.stack(
        [
            kde_fine,
            kde_broad,
            energy,
            np.asarray(coherence, dtype=np.float64),
        ],
        axis=0,
    )
    stack = np.where(valid[None, :, :], stack, 0.0)
    stack = np.nan_to_num(stack, nan=0.0, posinf=0.0, neginf=0.0)
    return np.ascontiguousarray(stack, dtype=np.float32)


def plan_time_chunks(
    start: date,
    end: date,
    count_fn: Callable[[date, date], int],
    limit: int = MAX_COMCAT_EVENTS,
) -> list[tuple[date, date]]:
    """Split ``[start, end)`` until each window's event count is ``<= limit``.

    Splits prefer decade boundaries, then calendar years, then months, then a
    midpoint day. ``count_fn(start, end)`` returns the number of events in that
    half-open window. An empty catalog returns an empty list. A window that is
    still over the limit and cannot be split raises ``RuntimeError``.
    """
    if end <= start:
        raise ValueError("end date must be after start date")
    if limit < 1:
        raise ValueError("limit must be >= 1")
    count = int(count_fn(start, end))
    if count < 0:
        raise ValueError("event count must be >= 0")
    if count == 0:
        return []
    if count <= limit:
        return [(start, end)]
    children = _child_windows(start, end)
    if not children:
        raise RuntimeError(
            f"ComCat window {start.isoformat()}..{end.isoformat()} reports {count} "
            f"events, above the {limit}-event limit, and cannot be split further"
        )
    chunks: list[tuple[date, date]] = []
    for child_start, child_end in children:
        chunks.extend(plan_time_chunks(child_start, child_end, count_fn, limit=limit))
    return chunks


def _child_windows(start: date, end: date) -> list[tuple[date, date]] | None:
    for cuts in (_decade_cuts(start, end), _year_cuts(start, end), _month_cuts(start, end)):
        if cuts:
            return _windows_from_cuts(start, end, cuts)
    span = (end - start).days
    if span >= 2:
        mid = start + timedelta(days=span // 2)
        if start < mid < end:
            return [(start, mid), (mid, end)]
    return None


def _windows_from_cuts(start: date, end: date, cuts: list[date]) -> list[tuple[date, date]]:
    edges = [start, *cuts, end]
    return [(edges[index], edges[index + 1]) for index in range(len(edges) - 1)]


def _decade_cuts(start: date, end: date) -> list[date]:
    year = (start.year // 10) * 10 + 10
    cuts: list[date] = []
    while True:
        edge = date(year, 1, 1)
        if edge >= end:
            break
        if edge > start:
            cuts.append(edge)
        year += 10
    return cuts


def _year_cuts(start: date, end: date) -> list[date]:
    cuts: list[date] = []
    year = start.year + 1
    while True:
        edge = date(year, 1, 1)
        if edge >= end:
            break
        if edge > start:
            cuts.append(edge)
        year += 1
    return cuts


def _month_cuts(start: date, end: date) -> list[date]:
    cuts: list[date] = []
    year, month = start.year, start.month
    while True:
        month += 1
        if month == 13:
            month = 1
            year += 1
        edge = date(year, month, 1)
        if edge >= end:
            break
        if edge > start:
            cuts.append(edge)
    return cuts


def build_query_url(
    bbox: tuple[float, float, float, float],
    start: date,
    end: date,
    min_magnitude: float,
    *,
    count: bool = False,
    limit: int = MAX_COMCAT_EVENTS,
    event_type: str | None = "earthquake",
) -> str:
    """FDSN event query URL. ``bbox`` is ``(min_lon, min_lat, max_lon, max_lat)``."""
    min_lon, min_lat, max_lon, max_lat = (float(value) for value in bbox)
    if min_lon > max_lon or min_lat > max_lat:
        raise ValueError("bbox must be min_lon,min_lat,max_lon,max_lat with min <= max")
    if end <= start:
        raise ValueError("end date must be after start date")
    params: dict[str, str] = {
        "format": "count" if count else "geojson",
        "starttime": start.isoformat(),
        "endtime": end.isoformat(),
        "minmagnitude": f"{float(min_magnitude):g}",
        "minlongitude": f"{min_lon:.6f}",
        "maxlongitude": f"{max_lon:.6f}",
        "minlatitude": f"{min_lat:.6f}",
        "maxlatitude": f"{max_lat:.6f}",
        "orderby": "time-asc",
    }
    if not count:
        params["limit"] = str(int(limit))
    if event_type:
        params["eventtype"] = event_type
    return COMCAT_ENDPOINT + "?" + urllib.parse.urlencode(params)


def cache_file_for(
    cache_dir: Path,
    kind: str,
    bbox: tuple[float, float, float, float],
    start: date,
    end: date,
    min_magnitude: float,
) -> Path:
    """Stable cache path under ``data/external/comcat`` (or another cache dir)."""
    key = (
        f"{kind}|{bbox[0]:.5f},{bbox[1]:.5f},{bbox[2]:.5f},{bbox[3]:.5f}|"
        f"{start.isoformat()}|{end.isoformat()}|m{float(min_magnitude):g}"
    )
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
    return Path(cache_dir) / f"comcat_{kind}_{digest}.{'txt' if kind == 'count' else 'geojson'}"


def http_get(
    url: str,
    *,
    retries: int = 5,
    timeout: float = 60.0,
    opener: Callable[..., Any] | None = None,
    sleeper: Callable[[float], None] = time.sleep,
) -> bytes:
    """GET ``url`` with exponential backoff. HTTP 400 and 404 are not retried."""
    if retries < 1:
        raise ValueError("retries must be >= 1")
    fetch = opener if opener is not None else urllib.request.urlopen
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            with fetch(request, timeout=timeout) as response:
                status = int(getattr(response, "status", 200))
                payload = response.read()
            if status >= 400:
                raise urllib.error.HTTPError(url, status, f"HTTP {status}", hdrs=None, fp=None)
            return payload
        except urllib.error.HTTPError as exc:
            if exc.code in {400, 404}:
                raise
            last_error = exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
        if attempt + 1 < retries:
            sleeper(min(30.0, 2.0**attempt))
    raise RuntimeError(f"ComCat request failed after {retries} attempts: {last_error}") from last_error


def fetch_comcat_events(
    bbox: tuple[float, float, float, float],
    start: date,
    end: date,
    min_magnitude: float = DEFAULT_MIN_MAGNITUDE,
    *,
    cache_dir: Path | None = None,
    retries: int = 5,
    timeout: float = 60.0,
    opener: Callable[..., Any] | None = None,
    sleeper: Callable[[float], None] = time.sleep,
    event_type: str | None = "earthquake",
    limit: int = MAX_COMCAT_EVENTS,
) -> tuple[list[Earthquake], dict[str, Any]]:
    """Download (or read from cache) every event in the window, chunked by time.

    Returns the deduped event list and a GeoJSON FeatureCollection suitable for
    the local cache. ``opener`` and ``sleeper`` exist so tests can run offline.
    """

    def count_fn(window_start: date, window_end: date) -> int:
        return _cached_count(
            bbox,
            window_start,
            window_end,
            min_magnitude,
            cache_dir=cache_dir,
            retries=retries,
            timeout=timeout,
            opener=opener,
            sleeper=sleeper,
            event_type=event_type,
        )

    chunks = plan_time_chunks(start, end, count_fn, limit=limit)
    features: list[dict[str, Any]] = []
    for chunk_start, chunk_end in chunks:
        payload = _cached_geojson(
            bbox,
            chunk_start,
            chunk_end,
            min_magnitude,
            cache_dir=cache_dir,
            retries=retries,
            timeout=timeout,
            opener=opener,
            sleeper=sleeper,
            event_type=event_type,
            limit=limit,
        )
        features.extend(payload.get("features") or [])
    events = dedupe_events(events_from_geojson({"type": "FeatureCollection", "features": features}))
    collection = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "id": event.event_id,
                "properties": {
                    "mag": event.magnitude,
                    "time": event.time,
                    "id": event.event_id,
                },
                "geometry": {
                    "type": "Point",
                    "coordinates": [event.longitude, event.latitude],
                },
            }
            for event in events
        ],
        "comcat": {
            "bbox": list(bbox),
            "start": start.isoformat(),
            "end": end.isoformat(),
            "min_magnitude": float(min_magnitude),
            "n_chunks": len(chunks),
            "n_events": len(events),
            "license": COMCAT_LICENSE,
            "attribution": COMCAT_ATTRIBUTION,
        },
    }
    return events, collection


def _cached_count(
    bbox: tuple[float, float, float, float],
    start: date,
    end: date,
    min_magnitude: float,
    *,
    cache_dir: Path | None,
    retries: int,
    timeout: float,
    opener: Callable[..., Any] | None,
    sleeper: Callable[[float], None],
    event_type: str | None,
) -> int:
    path = None if cache_dir is None else cache_file_for(cache_dir, "count", bbox, start, end, min_magnitude)
    if path is not None and path.is_file():
        return int(path.read_text(encoding="utf-8").strip())
    url = build_query_url(
        bbox, start, end, min_magnitude, count=True, event_type=event_type
    )
    body = http_get(url, retries=retries, timeout=timeout, opener=opener, sleeper=sleeper)
    count = int(body.decode("utf-8").strip())
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(count) + "\n", encoding="utf-8")
    return count


def _cached_geojson(
    bbox: tuple[float, float, float, float],
    start: date,
    end: date,
    min_magnitude: float,
    *,
    cache_dir: Path | None,
    retries: int,
    timeout: float,
    opener: Callable[..., Any] | None,
    sleeper: Callable[[float], None],
    event_type: str | None,
    limit: int,
) -> dict[str, Any]:
    path = None if cache_dir is None else cache_file_for(cache_dir, "events", bbox, start, end, min_magnitude)
    if path is not None and path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    url = build_query_url(
        bbox,
        start,
        end,
        min_magnitude,
        count=False,
        limit=limit,
        event_type=event_type,
    )
    body = http_get(url, retries=retries, timeout=timeout, opener=opener, sleeper=sleeper)
    payload = json.loads(body.decode("utf-8"))
    if payload.get("type") != "FeatureCollection":
        raise RuntimeError("ComCat response was not a GeoJSON FeatureCollection")
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    return payload
