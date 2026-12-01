"""Offline checks for the USGS ComCat density, moment, and chunked fetch."""

from __future__ import annotations

import json
import subprocess
import sys
import urllib.error
import urllib.parse
from datetime import date
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from gems.seismicity_comcat import (
    CHANNEL_NAMES,
    Earthquake,
    build_query_url,
    dedupe_events,
    events_from_geojson,
    fetch_comcat_events,
    http_get,
    plan_time_chunks,
    project_epicenters,
    rasterize_epicenters,
    seismic_moment,
)

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "fetch_comcat_seismicity.py"
LEDGER = REPO / "docs" / "EXTERNAL_DATA_LEDGER.md"


class _Response:
    def __init__(self, payload: bytes, status: int = 200):
        self._payload = payload
        self.status = status

    def read(self) -> bytes:
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


def test_seismic_moment_matches_hanks_kanamori():
    assert seismic_moment(6.0) == pytest.approx(10 ** (1.5 * 6.0 + 9.1))
    assert seismic_moment(6.0) / seismic_moment(2.0) == pytest.approx(1e6)


def test_geojson_skips_non_points_and_missing_magnitudes():
    payload = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "id": "ok",
                "properties": {"mag": 2.5, "time": "1990-01-01"},
                "geometry": {"type": "Point", "coordinates": [-117.5, 39.0]},
            },
            {
                "type": "Feature",
                "properties": {"mag": 4.0},
                "geometry": {"type": "LineString", "coordinates": [[0, 0], [1, 1]]},
            },
            {
                "type": "Feature",
                "properties": {},
                "geometry": {"type": "Point", "coordinates": [-117.0, 39.0]},
            },
            {
                "type": "Feature",
                "properties": {"mag": None},
                "geometry": {"type": "Point", "coordinates": [-117.0, 39.2]},
            },
        ],
    }
    events = events_from_geojson(payload)
    assert len(events) == 1
    assert events[0].event_id == "ok"
    assert events[0].magnitude == pytest.approx(2.5)


def test_dedupe_keeps_one_copy_of_a_boundary_event():
    event = Earthquake(-117.0, 39.0, 2.0, event_id="abc")
    other = Earthquake(-116.0, 38.5, 3.0, event_id="def")
    assert len(dedupe_events([event, event, other])) == 2


def test_plan_time_chunks_uses_decades_then_stops_under_the_cap():
    def count(start: date, end: date) -> int:
        days = (end - start).days
        if days > 4000:
            return 50_000
        return 100

    chunks = plan_time_chunks(date(1970, 1, 1), date(1990, 1, 1), count, limit=20_000)
    assert chunks == [
        (date(1970, 1, 1), date(1980, 1, 1)),
        (date(1980, 1, 1), date(1990, 1, 1)),
    ]


def test_plan_time_chunks_splits_an_over_cap_decade_into_years():
    def count(start: date, end: date) -> int:
        if (end - start).days > 370:
            return 25_000
        return 10

    chunks = plan_time_chunks(date(1970, 1, 1), date(1972, 1, 1), count, limit=20_000)
    assert chunks == [
        (date(1970, 1, 1), date(1971, 1, 1)),
        (date(1971, 1, 1), date(1972, 1, 1)),
    ]


def test_plan_time_chunks_empty_and_unsplittable():
    assert plan_time_chunks(date(2000, 1, 1), date(2001, 1, 1), lambda _s, _e: 0) == []
    with pytest.raises(RuntimeError, match="cannot be split"):
        plan_time_chunks(
            date(1970, 1, 1),
            date(1970, 1, 2),
            lambda _s, _e: 20_001,
            limit=20_000,
        )


def test_http_get_retries_then_returns_the_body():
    calls = {"n": 0}
    sleeps: list[float] = []

    def opener(request, timeout=None):
        calls["n"] += 1
        if calls["n"] < 3:
            raise urllib.error.URLError("temporary")
        return _Response(b"42")

    body = http_get(
        "https://earthquake.usgs.gov/example",
        retries=4,
        opener=opener,
        sleeper=sleeps.append,
    )
    assert body == b"42"
    assert sleeps == [1.0, 2.0]


def test_http_get_does_not_retry_a_400():
    calls = {"n": 0}

    def opener(request, timeout=None):
        calls["n"] += 1
        raise urllib.error.HTTPError(request.full_url, 400, "bad", hdrs=None, fp=None)

    with pytest.raises(urllib.error.HTTPError):
        http_get("https://example.test", retries=4, opener=opener, sleeper=lambda _s: None)
    assert calls["n"] == 1


def test_fetch_chunks_merges_dedupes_and_uses_the_cache(tmp_path: Path):
    catalog = {
        ("1970-01-01", "1980-01-01"): [_point("a", -117.0, 39.0, 2.0)],
        ("1980-01-01", "1990-01-01"): [
            _point("b", -117.2, 39.1, 3.5),
            _point("a", -117.0, 39.0, 2.0),
        ],
    }
    calls = {"n": 0}

    def opener(request, timeout=None):
        calls["n"] += 1
        query = urllib.parse.parse_qs(urllib.parse.urlparse(request.full_url).query)
        start, end = query["starttime"][0], query["endtime"][0]
        if query["format"][0] == "count":
            payload = b"25000" if (start, end) == ("1970-01-01", "1990-01-01") else b"2"
            return _Response(payload)
        features = catalog.get((start, end), [])
        body = json.dumps({"type": "FeatureCollection", "features": features}).encode()
        return _Response(body)

    bbox = (-118.0, 38.0, -116.0, 40.0)
    events, collection = fetch_comcat_events(
        bbox,
        date(1970, 1, 1),
        date(1990, 1, 1),
        cache_dir=tmp_path,
        opener=opener,
        sleeper=lambda _s: None,
    )
    assert sorted(event.event_id for event in events) == ["a", "b"]
    assert collection["comcat"]["n_chunks"] == 2
    assert calls["n"] > 0
    seen = calls["n"]

    def fail(_request, timeout=None):
        raise AssertionError("network used after a warm cache")

    cached, _collection = fetch_comcat_events(
        bbox,
        date(1970, 1, 1),
        date(1990, 1, 1),
        cache_dir=tmp_path,
        opener=fail,
        sleeper=lambda _s: None,
    )
    assert len(cached) == 2
    assert calls["n"] == seen


def test_query_url_carries_the_bbox_and_the_event_cap():
    url = build_query_url(
        (-119.6, 37.3, -116.2, 40.7),
        date(1970, 1, 1),
        date(1980, 1, 1),
        1.0,
    )
    query = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
    assert query["format"] == ["geojson"]
    assert query["limit"] == ["20000"]
    assert query["minmagnitude"] == ["1"]
    assert query["eventtype"] == ["earthquake"]
    assert query["minlongitude"] == ["-119.600000"]
    assert float(query["maxlatitude"][0]) == pytest.approx(40.7)


def test_raster_stack_is_finite_and_tracks_a_lineament_and_a_large_event():
    height, width = 48, 48
    transform = from_origin(0.0, height * 100.0, 100.0, 100.0)
    xy = []
    mag = []
    for row in range(10, 40):
        xy.append((2450.0, height * 100.0 - (row + 0.5) * 100.0))
        mag.append(2.0)
    xy.append((850.0, height * 100.0 - 24.5 * 100.0))
    mag.append(6.0)
    xy.append((550.0, height * 100.0 - 5.5 * 100.0))
    mag.append(2.0)
    stack = rasterize_epicenters(
        np.asarray(xy),
        np.asarray(mag),
        transform,
        (height, width),
        fine_sigma=1.0,
        broad_sigma=3.0,
        energy_sigma=1.0,
    )
    assert stack.shape == (len(CHANNEL_NAMES), height, width)
    assert stack.dtype == np.float32
    assert np.all(np.isfinite(stack))
    fine, broad, energy, coherence = stack
    assert fine[:, 24].mean() > fine[:, 2].mean()
    assert broad[:, 24].mean() > 0.0
    # An isolated M6 stays above an isolated M2 after the same Gaussian.
    assert energy[24, 8] > energy[5, 5]
    assert coherence[:, 24].mean() > coherence[:3, :3].mean()
    outside = rasterize_epicenters(
        np.array([[-1_000.0, -1_000.0]]),
        np.array([4.0]),
        transform,
        (height, width),
    )
    assert outside.sum() == 0.0


def test_projected_epicenter_lands_on_the_template_pixel():
    events = [Earthquake(-117.5, 39.0, 2.2, event_id="nv")]
    xy, mag = project_epicenters(events, 32611)
    x, y = float(xy[0, 0]), float(xy[0, 1])
    transform = from_origin(x - 500.0, y + 500.0, 100.0, 100.0)
    stack = rasterize_epicenters(xy, mag, transform, (10, 10), fine_sigma=1.0, broad_sigma=2.0)
    assert stack[0, 5, 5] == pytest.approx(stack[0].max())
    assert stack[0, 5, 5] > 0.0


def test_cli_local_geojson_writes_npy_and_manifest(tmp_path: Path):
    height, width = 20, 22
    template = tmp_path / "template.tif"
    transform = from_origin(500_000.0, 4_400_000.0, 100.0, 100.0)
    with rasterio.open(
        template,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="float32",
        crs="EPSG:32611",
        transform=transform,
    ) as dst:
        dst.write(np.ones((height, width), dtype=np.float32), 1)
    # A point inside the template, expressed in WGS84 via the inverse of a known UTM point.
    from gems.macrostrat_faults import project_xy

    lon, lat = project_xy([500_000.0 + 1_050.0], [4_400_000.0 - 1_050.0], 32611, 4326)
    geojson = tmp_path / "events.geojson"
    geojson.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "id": "local-1",
                        "properties": {"mag": 3.2},
                        "geometry": {
                            "type": "Point",
                            "coordinates": [float(lon[0]), float(lat[0])],
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "comcat.npy"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--template-tif",
            str(template),
            "--local-geojson",
            str(geojson),
            "--output",
            str(output),
            "--fine-sigma",
            "1",
            "--broad-sigma",
            "2",
            "--energy-sigma",
            "1",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    stack = np.load(output)
    manifest = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
    assert stack.shape == (4, height, width)
    assert stack.dtype == np.float32
    assert np.all(np.isfinite(stack))
    assert stack[0].max() > 0.0
    assert manifest["channels"] == list(CHANNEL_NAMES)
    assert manifest["license"].startswith("Public domain")
    assert manifest["n_events"] == 1


def test_ledger_keeps_prior_rows_and_records_comcat():
    text = LEDGER.read_text(encoding="utf-8")
    assert "USGS 3DEP 1/3 arc-second DEM (~10 m)" in text
    assert "Macrostrat geologic map lines (`type` contains `fault`)" in text
    assert "source_id` **466**" in text
    assert "No Nevada Bureau of Mines and Geology" in text
    assert "USGS ComCat Earthquake Catalog" in text
    assert "https://earthquake.usgs.gov/fdsnws/event/1/query" in text
    assert "10.5066/F7MS3QZH" in text
    assert "data/external/comcat/" in text


def _point(event_id: str, lon: float, lat: float, mag: float) -> dict:
    return {
        "type": "Feature",
        "id": event_id,
        "properties": {"mag": mag, "id": event_id},
        "geometry": {"type": "Point", "coordinates": [lon, lat]},
    }
