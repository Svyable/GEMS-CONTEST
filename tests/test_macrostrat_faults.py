"""Macrostrat fault rasterizer: lines, novel-fault buffer, metric kernel, CLI."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Self

import numpy as np
import pytest
from scipy.ndimage import distance_transform_edt

from gems.macrostrat_faults import (
    CHANNEL_NAMES,
    DECAY_RADIUS_PX,
    MACROSTRAT_TILE_URL,
    NBMG_UNCLEARED_SOURCE_IDS,
    decode_mvt_line_features,
    fetch_fault_geojson,
    grid_for_wgs84_bbox,
    rasterize_fault_lines,
    tiles_for_bbox,
    utm_to_wgs84,
    wgs84_to_utm,
)

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "fetch_macrostrat_faults.py"

# pyproj EPSG:32611 control, longitude -117, latitude 39 (central meridian).
_UTM_EASTING = 500000.0
_UTM_NORTHING = 4316776.583210085
# pyproj EPSG:32711 control, longitude -117, latitude -39.
_UTM_SOUTH_NORTHING = 5683223.416789915


def _north_up(height: int) -> tuple[float, float, float, float, float, float]:
    """Pixel-size-1 north-up affine. Pixel (col, row) covers [col, col+1) x map y."""
    return (1.0, 0.0, 0.0, 0.0, -1.0, float(height))


def _center(col: float, row: float, height: int) -> list[float]:
    return [col + 0.5, height - (row + 0.5)]


def _varint(value: int) -> bytes:
    if value < 0:
        raise ValueError("varint must be non-negative")
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _zigzag(value: int) -> int:
    return (value << 1) if value >= 0 else ((-value) << 1) - 1


def _field_varint(field: int, value: int) -> bytes:
    return _varint((field << 3) | 0) + _varint(value)


def _field_bytes(field: int, payload: bytes) -> bytes:
    return _varint((field << 3) | 2) + _varint(len(payload)) + payload


def _line_commands(parts: list[list[tuple[int, int]]]) -> list[int]:
    """MVT commands. The cursor carries across parts, so later MoveTos are deltas."""
    x = 0
    y = 0
    commands: list[int] = []
    for part in parts:
        commands.extend(((1 << 3) | 1, _zigzag(part[0][0] - x), _zigzag(part[0][1] - y)))
        x, y = part[0]
        rest = part[1:]
        if rest:
            commands.append((len(rest) << 3) | 2)
            for px, py in rest:
                commands.extend((_zigzag(px - x), _zigzag(py - y)))
                x, y = px, py
    return commands


def _mvt_tile() -> bytes:
    """One z/x/y tile with a fault, a thrust fault, a contact, and an NBMG fault."""
    keys = [b"type", b"source_id", b"line_id", b"descrip"]
    values = [
        _field_bytes(1, b"fault"),
        _field_varint(5, 10),
        _field_varint(5, 1001),
        _field_bytes(1, b"Fault, certain"),
        _field_bytes(1, b"contact"),
        _field_varint(5, 466),
        _field_bytes(1, b"thrust fault"),
        _field_varint(5, 12),
    ]
    geometries = [
        _line_commands([[(100, 200), (180, 240)], [(300, 300), (360, 300)]]),
        _line_commands([[(10, 10), (20, 40)]]),
        _line_commands([[(40, 40), (80, 40)]]),
        _line_commands([[(400, 500), (420, 560)]]),
    ]
    tags = [
        [0, 0, 1, 1, 2, 2, 3, 3],  # fault, source 10, line 1001
        [0, 4, 1, 1],  # contact, source 10
        [0, 0, 1, 5, 2, 2],  # fault, source 466
        [0, 6, 1, 7, 2, 2],  # thrust fault, source 12
    ]
    layer = _field_bytes(1, b"lines")
    for tag, geom in zip(tags, geometries, strict=True):
        feature = _field_bytes(2, b"".join(_varint(item) for item in tag))
        feature += _field_varint(3, 2)
        feature += _field_bytes(4, b"".join(_varint(item) for item in geom))
        layer += _field_bytes(2, feature)
    for key in keys:
        layer += _field_bytes(3, key)
    for value in values:
        layer += _field_bytes(4, value)
    layer += _field_varint(5, 4096)
    layer += _field_varint(15, 2)
    return _field_bytes(3, layer)


def _expected_lonlat(px: int, py: int) -> tuple[float, float]:
    extent = 4096.0
    n = 1.0  # zoom 0, one world tile
    lon = (px / extent) / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * (py / extent) / n))))
    return round(lon, 7), round(lat, 7)


def test_linestring_and_multilinestring_rasterize_axis_and_diagonal() -> None:
    height, width = 12, 16
    transform = _north_up(height)
    horizontal = [_center(1, 5, height), _center(10, 5, height)]
    vertical = [_center(3, 2, height), _center(3, 8, height)]
    diagonal = [_center(col, col, height) for col in range(1, 7)]
    collection = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"type": "fault"},
                "geometry": {"type": "LineString", "coordinates": horizontal},
            },
            {
                "type": "Feature",
                "properties": {},
                "geometry": {"type": "MultiLineString", "coordinates": [vertical, diagonal]},
            },
        ],
    }
    burned = rasterize_fault_lines(collection, transform, (height, width))
    mask = burned["macrostrat_fault_all"]
    assert mask.dtype == np.float32
    assert mask.shape == (height, width)
    assert set(burned) == set(CHANNEL_NAMES)

    expected = np.zeros((height, width), dtype=bool)
    expected[5, 1:11] = True
    expected[2:9, 3] = True
    for col in range(1, 7):
        expected[col, col] = True
    np.testing.assert_array_equal(mask > 0, expected)

    outside = [_center(-4, 4, height), _center(3, 4, height)]
    clipped = rasterize_fault_lines([outside], transform, (height, width))
    clipped_mask = clipped["macrostrat_fault_all"] > 0
    assert clipped_mask[4, 0:4].all()
    assert int(clipped_mask.sum()) == 4

    missed = rasterize_fault_lines(
        [[_center(40, 1, height), _center(50, 1, height)]], transform, (height, width)
    )
    assert float(missed["macrostrat_fault_all"].sum()) == 0.0


def test_known_fault_mask_excludes_buffered_pixels_and_keeps_novel() -> None:
    height, width = 16, 12
    transform = _north_up(height)
    lines = [
        [_center(1, 5, height), _center(8, 5, height)],  # on the known fault
        [_center(1, 6, height), _center(8, 6, height)],  # 1 px away, inside buffer
        [_center(1, 7, height), _center(8, 7, height)],  # 2 px away, strictly outside
        [_center(1, 12, height), _center(8, 12, height)],  # far novel trace
    ]
    known = np.zeros((height, width), dtype=np.uint8)
    known[5, :] = 1
    burned = rasterize_fault_lines(
        lines, transform, (height, width), known_faults_mask=known, buffer_px=1
    )
    novel = burned["macrostrat_fault_novel"] > 0
    everything = burned["macrostrat_fault_all"] > 0

    assert everything[5, 1:9].all()
    assert everything[6, 1:9].all()
    assert not novel[5].any()
    assert not novel[6].any()
    assert novel[7, 1:9].all()
    assert novel[12, 1:9].all()
    # The far trace is unchanged by the known-fault buffer.
    np.testing.assert_array_equal(novel[12], everything[12])
    assert int(novel.sum()) == int(everything[7].sum() + everything[12].sum())


def test_triangular_distance_decay_matches_gems_kernel() -> None:
    height, width = 20, 24
    transform = _north_up(height)
    line = [_center(2, 8, height), _center(20, 8, height)]
    burned = rasterize_fault_lines([line], transform, (height, width))
    decay = burned["macrostrat_dist_decay"]
    column = 10
    assert decay[8, column] == pytest.approx(1.0)
    assert decay[7, column] == pytest.approx(1.0 - 1.0 / DECAY_RADIUS_PX)
    assert decay[6, column] == pytest.approx(1.0 - 2.0 / DECAY_RADIUS_PX)
    assert decay[5, column] == pytest.approx(0.0)
    assert decay[9, column] == pytest.approx(2.0 / 3.0)
    assert decay[10, column] == pytest.approx(1.0 / 3.0)
    assert decay[11, column] == pytest.approx(0.0)
    assert decay[8, column] == pytest.approx(1.0)
    # Kernel is zero at and beyond 3 px, including the far corner.
    assert float(decay[0, 0]) == 0.0
    assert float(decay.max()) == pytest.approx(1.0)
    assert float(decay.min()) == 0.0


def test_novel_distance_decay_ignores_excluded_faults() -> None:
    height, width = 20, 10
    transform = _north_up(height)
    known_line = [_center(1, 2, height), _center(8, 2, height)]
    novel_line = [_center(1, 12, height), _center(8, 12, height)]
    known = np.zeros((height, width), dtype=np.float32)
    known[2, :] = 1.0
    known[0, 0] = np.nan
    burned = rasterize_fault_lines(
        [known_line, novel_line],
        transform,
        (height, width),
        known_faults_mask=known,
        buffer_px=1,
    )
    assert burned["macrostrat_dist_decay"][3, 4] == pytest.approx(2.0 / 3.0)
    assert float(burned["macrostrat_novel_dist_decay"][3, 4]) == 0.0
    assert burned["macrostrat_novel_dist_decay"][12, 4] == pytest.approx(1.0)
    assert burned["macrostrat_novel_dist_decay"][11, 4] == pytest.approx(2.0 / 3.0)
    assert float(burned["macrostrat_fault_novel"][2].sum()) == 0.0
    np.testing.assert_array_equal(
        burned["macrostrat_fault_novel"][12], burned["macrostrat_fault_all"][12]
    )


def test_decode_mvt_filters_faults_and_drops_uncleared_nbmg_source() -> None:
    tile = _mvt_tile()
    decoded = decode_mvt_line_features(tile, 0, 0, 0)
    assert len(decoded) == 4
    multi = decoded[0]
    assert multi["geometry"]["type"] == "MultiLineString"
    assert multi["properties"]["type"] == "fault"
    assert multi["properties"]["source_id"] == 10
    assert multi["properties"]["line_id"] == 1001
    assert multi["properties"]["descrip"] == "Fault, certain"
    first = multi["geometry"]["coordinates"][0][0]
    assert first == list(_expected_lonlat(100, 200))
    last = multi["geometry"]["coordinates"][0][1]
    assert last == list(_expected_lonlat(180, 240))
    assert multi["geometry"]["coordinates"][1][0] == list(_expected_lonlat(300, 300))

    class _Response:
        def __init__(self, payload: bytes) -> None:
            self._payload = payload

        def read(self) -> bytes:
            return self._payload

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_args: object) -> bool:
            return False

    def _urlopen(_request: object, timeout: float = 30.0) -> _Response:
        assert timeout == 60.0
        return _Response(tile)

    collection = fetch_fault_geojson((-10.0, -10.0, 10.0, 10.0), zoom=0, urlopen=_urlopen)
    kept_types = sorted(feature["properties"]["type"] for feature in collection["features"])
    kept_sources = sorted(feature["properties"]["source_id"] for feature in collection["features"])
    assert kept_types == ["fault", "thrust fault"]
    assert kept_sources == [10, 12]
    assert 466 not in kept_sources
    assert 466 in NBMG_UNCLEARED_SOURCE_IDS
    assert collection["license"] == "CC BY 4.0"
    assert MACROSTRAT_TILE_URL in collection["macrostrat"]["endpoint"]


def test_numpy_utm_matches_pyproj_control_and_grid_covers_bbox() -> None:
    easting, northing = wgs84_to_utm(-117.0, 39.0, 11, northern=True)
    assert float(easting) == pytest.approx(_UTM_EASTING, abs=0.05)
    assert float(northing) == pytest.approx(_UTM_NORTHING, abs=0.05)
    south_e, south_n = wgs84_to_utm(-117.0, -39.0, 11, northern=False)
    assert float(south_e) == pytest.approx(_UTM_EASTING, abs=0.05)
    assert float(south_n) == pytest.approx(_UTM_SOUTH_NORTHING, abs=0.05)
    lon, lat = utm_to_wgs84(easting, northing, 11, northern=True)
    assert float(lon) == pytest.approx(-117.0, abs=1e-7)
    assert float(lat) == pytest.approx(39.0, abs=1e-7)

    grid = grid_for_wgs84_bbox((-117.02, 38.99, -116.98, 39.02), resolution=100.0)
    assert grid.epsg == 32611
    assert grid.resolution_m == pytest.approx(100.0)
    assert grid.height * grid.width < 5000
    point_x, point_y = wgs84_to_utm(-117.0, 39.0, 11)
    col = (float(point_x) - grid.transform[2]) / grid.transform[0]
    row = (float(point_y) - grid.transform[5]) / grid.transform[4]
    assert 0 <= col < grid.width
    assert 0 <= row < grid.height

    tiles = tiles_for_bbox((-117.5, 38.5, -117.0, 39.2), 10)
    assert len(tiles) == len(set(tiles))
    assert all(tile[0] == 10 for tile in tiles)
    xs = [tile[1] for tile in tiles]
    ys = [tile[2] for tile in tiles]
    assert max(xs) - min(xs) + 1 == len(set(xs))
    assert (max(xs) - min(xs) + 1) * (max(ys) - min(ys) + 1) == len(tiles)


def test_rejects_bad_grid_inputs() -> None:
    transform = _north_up(4)
    with pytest.raises(ValueError, match="buffer_px"):
        rasterize_fault_lines([], transform, (4, 4), buffer_px=-1)
    with pytest.raises(ValueError, match="known_faults_mask"):
        rasterize_fault_lines([], transform, (4, 4), known_faults_mask=np.zeros((3, 3)))
    with pytest.raises(ValueError, match="singular"):
        rasterize_fault_lines([], (0, 0, 0, 0, 0, 0), (4, 4))
    with pytest.raises(ValueError, match="bbox"):
        tiles_for_bbox((10, 0, -10, 1), 4)
    empty = rasterize_fault_lines(None, transform, (4, 5))
    assert empty["macrostrat_dist_decay"].shape == (4, 5)
    assert float(empty["macrostrat_dist_decay"].sum()) == 0.0


def test_cli_help() -> None:
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "--local-geojson" in result.stdout
    assert "--template-tif" in result.stdout
    assert "--known-faults-tif" in result.stdout
    assert "macrostrat_fault_novel" in result.stdout or "fault" in result.stdout


def test_cli_local_geojson_end_to_end(tmp_path: Path) -> None:
    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"type": "fault", "source_id": 10, "line_id": 7},
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[-117.01, 39.000], [-116.99, 39.000]],
                },
            },
            {
                "type": "Feature",
                "properties": {"type": "thrust fault", "source_id": 12},
                "geometry": {
                    "type": "MultiLineString",
                    "coordinates": [[[-117.01, 39.012], [-116.99, 39.012]]],
                },
            },
            {
                "type": "Feature",
                "properties": {"type": "contact", "source_id": 10},
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[-117.01, 39.006], [-116.99, 39.006]],
                },
            },
            {
                "type": "Feature",
                "properties": {"type": "fault", "source_id": 466},
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[-117.01, 39.018], [-116.99, 39.018]],
                },
            },
        ],
    }
    geojson_path = tmp_path / "faults.geojson"
    geojson_path.write_text(json.dumps(geojson), encoding="utf-8")
    output = tmp_path / "stack.npy"
    cache = tmp_path / "cache.geojson"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--bbox=-117.02,38.995,-116.98,39.025",
            "--local-geojson",
            str(geojson_path),
            "--cache",
            str(cache),
            "--resolution",
            "100",
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    stack = np.load(output)
    assert stack.dtype == np.float32
    assert stack.shape[0] == 4
    assert stack.shape[1] > 1 and stack.shape[2] > 1
    assert np.isfinite(stack).all()
    assert float(stack.min()) >= 0.0
    assert float(stack.max()) <= 1.0
    assert int((stack[0] > 0).sum()) > 0
    np.testing.assert_array_equal(stack[0], stack[1])
    present = stack[0] > 0
    dist = distance_transform_edt(~present)
    expected = np.maximum(1.0 - dist / 3.0, 0.0).astype(np.float32)
    np.testing.assert_allclose(stack[2], expected, atol=1e-6)
    neighbor = _orthogonal_neighbor(present)
    assert stack[2][neighbor] == pytest.approx(2.0 / 3.0, abs=1e-5)

    manifest = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
    assert manifest["license"] == "CC BY 4.0"
    assert manifest["endpoint"]["tile_url_template"] == MACROSTRAT_TILE_URL
    assert 466 in manifest["excluded_source_ids"]
    assert manifest["channels"] == list(CHANNEL_NAMES)
    assert manifest["n_features"] == 2
    cached = json.loads(cache.read_text(encoding="utf-8"))
    assert cached["type"] == "FeatureCollection"
    assert len(cached["features"]) == 2
    assert {feature["properties"]["source_id"] for feature in cached["features"]} == {10, 12}

    rasterio = pytest.importorskip("rasterio")
    from rasterio.crs import CRS
    from rasterio.transform import Affine

    template = tmp_path / "template.tif"
    known_path = tmp_path / "known.tif"
    transform = Affine(*manifest["grid"]["transform"])
    profile = {
        "driver": "GTiff",
        "height": manifest["grid"]["height"],
        "width": manifest["grid"]["width"],
        "count": 1,
        "dtype": "float32",
        "crs": CRS.from_epsg(manifest["grid"]["epsg"]),
        "transform": transform,
    }
    with rasterio.open(template, "w", **profile) as dst:
        dst.write(np.zeros((1, profile["height"], profile["width"]), dtype=np.float32))
    # Mask only the southern fault run. The northern MultiLineString stays novel.
    rows = np.unique(np.argwhere(stack[0] > 0)[:, 0])
    assert len(rows) >= 2
    known = np.zeros((profile["height"], profile["width"]), dtype=np.float32)
    known[rows[0]] = 1.0
    with rasterio.open(known_path, "w", **profile) as dst:
        dst.write(known, 1)
    tif_out = tmp_path / "stack.tif"
    second = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--template-tif",
            str(template),
            "--known-faults-tif",
            str(known_path),
            "--local-geojson",
            str(geojson_path),
            "--buffer-px",
            "1",
            "--output",
            str(tif_out),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert second.returncode == 0, second.stderr
    with rasterio.open(tif_out) as src:
        assert src.count == 4
        assert src.crs.to_epsg() == 32611
        burned = src.read().astype(np.float32)
        assert list(src.descriptions) == list(CHANNEL_NAMES)
    assert burned.shape == stack.shape
    assert int((burned[0] > 0).sum()) == int((stack[0] > 0).sum())
    assert float(burned[1][rows[0]].sum()) == 0.0
    assert int((burned[1][rows[-1]] > 0).sum()) > 0
    assert float(burned[1].sum()) < float(burned[0].sum())


def _orthogonal_neighbor(fault: np.ndarray) -> tuple[int, int]:
    rows, cols = np.where(fault)
    height, width = fault.shape
    for row, col in zip(rows.tolist(), cols.tolist(), strict=True):
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            rr, cc = row + dr, col + dc
            if 0 <= rr < height and 0 <= cc < width and not fault[rr, cc]:
                return rr, cc
    raise AssertionError("fault raster has no orthogonal neighbor")
