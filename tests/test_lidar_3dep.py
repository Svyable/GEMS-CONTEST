"""10 m 3DEP scarp derivatives and the offline fetch CLI.

A 20 m ramp is two 10 m samples inside a 100 m cell. Aggregation must keep
that scarp in the upper-tail channels (``slope_p95``, ``profile_curv_p95``,
``hillshade_contrast_p95``, ``coherence_p95``) while flat cells stay near zero.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import urllib.error
from pathlib import Path

import numpy as np
import pytest

from gems.lidar_3dep import (
    AGGREGATION_SPECS,
    DERIVATIVE_KEYS,
    HILLSHADE_ALTITUDE_DEG,
    THREEDDEP_EXPORT_URL,
    aggregate_10m_to_100m,
    aggregated_channel_names,
    build_3dep_export_url,
    compute_10m_scarp_derivatives,
    iter_aligned_chunks,
    scarp_features_100m,
    snap_chunk_size,
)

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "fetch_3dep_10m_features.py"

SCARP_CHANNELS = (
    "slope_p95",
    "profile_curv_p95",
    "hillshade_contrast_p95",
    "coherence_p95",
)


def _load_script():
    spec = importlib.util.spec_from_file_location("fetch_3dep_10m_features", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _ramp(shape: tuple[int, int], *, axis: str, index: int, width: int, throw: float) -> np.ndarray:
    """Linear fault scarp ``width`` pixels wide. ``axis`` is the across-scarp direction."""
    dem = np.zeros(shape, dtype=np.float64)
    if axis == "col":
        dem[:, index + width :] = throw
        for step in range(width):
            dem[:, index + step] = throw * (step + 1) / (width + 1)
        return dem
    if axis == "row":
        dem[index + width :, :] = throw
        for step in range(width):
            dem[index + step, :] = throw * (step + 1) / (width + 1)
        return dem
    raise ValueError(axis)


def _stack_value(stack: np.ndarray, names: list[str], channel: str, row: int, col: int) -> float:
    return float(stack[names.index(channel), row, col])


@pytest.mark.parametrize("axis", ["col", "row"])
def test_thin_scarp_survives_100m_aggregation(axis: str):
    """A 2-of-10 ramp must dominate p95 channels; a distant flat cell must not."""
    dem = _ramp((80, 80), axis=axis, index=44, width=2, throw=12.0)
    stack, names = scarp_features_100m(dem, pixel_size_m=10.0, factor=10)
    assert stack.shape == (len(names), 8, 8)
    assert stack.dtype == np.float32
    assert np.isfinite(stack).all()
    assert names == aggregated_channel_names()

    # Cell 4 contains pixels 40:50, so the ramp at 44:46 occupies 2 of those 10.
    if axis == "col":
        scarp = (4, 4)
        flat = (4, 1)
    else:
        scarp = (4, 4)
        flat = (1, 4)

    slope_p95 = _stack_value(stack, names, "slope_p95", *scarp)
    slope_mean = _stack_value(stack, names, "slope_mean", *scarp)
    # 12 m over ~20 m is ~22°. The mean of the 100 m cell is diluted by the
    # eight flat sub-pixels; p95 keeps the ramp.
    assert slope_p95 > 15.0
    assert slope_p95 > slope_mean * 2.0
    assert _stack_value(stack, names, "slope_p95", *flat) < 0.5
    assert _stack_value(stack, names, "relief_p95", *scarp) > 10.0
    assert _stack_value(stack, names, "relief_p95", *flat) < 0.05
    assert _stack_value(stack, names, "profile_curv_p95", *scarp) > 0.02
    assert _stack_value(stack, names, "hillshade_contrast_p95", *scarp) > 0.2
    assert _stack_value(stack, names, "coherence_p95", *scarp) > 0.8

    for channel in SCARP_CHANNELS:
        scarp_value = _stack_value(stack, names, channel, *scarp)
        flat_value = _stack_value(stack, names, channel, *flat)
        assert scarp_value > flat_value * 10.0 + 1e-4, channel
        assert flat_value < 0.05, channel

    flat_shade = _stack_value(stack, names, "hillshade_az045_mean", *flat)
    assert flat_shade == pytest.approx(np.sin(np.deg2rad(HILLSHADE_ALTITUDE_DEG)), abs=1e-5)


def test_plan_curvature_tracks_contour_bend_not_a_straight_scarp():
    """Profile curvature is the straight-scarp break; plan curvature is the bend."""
    straight = _ramp((80, 80), axis="col", index=44, width=2, throw=12.0)
    stack, names = scarp_features_100m(straight, pixel_size_m=10.0, factor=10)
    assert _stack_value(stack, names, "plan_curv_p95", 4, 4) < 1e-4
    assert _stack_value(stack, names, "profile_curv_p95", 4, 4) > 0.02

    yy, xx = np.mgrid[-40:40, -40:40]
    cone = np.clip(30.0 - 0.5 * np.hypot(xx, yy), 0.0, None)
    derivatives = compute_10m_scarp_derivatives(cone, pixel_size_m=10.0)
    assert float(np.percentile(np.abs(derivatives["plan_curvature"]), 99)) > 0.002


def test_west_facing_scarp_is_lit_by_western_azimuths():
    """High ground to the east faces west, so SW/NW suns are brighter than NE/SE."""
    dem = _ramp((80, 80), axis="col", index=44, width=2, throw=12.0)
    stack, names = scarp_features_100m(dem, pixel_size_m=10.0, factor=10)
    western = 0.5 * (
        _stack_value(stack, names, "hillshade_az225_mean", 4, 4)
        + _stack_value(stack, names, "hillshade_az315_mean", 4, 4)
    )
    eastern = 0.5 * (
        _stack_value(stack, names, "hillshade_az045_mean", 4, 4)
        + _stack_value(stack, names, "hillshade_az135_mean", 4, 4)
    )
    assert western > eastern + 0.05


def test_flat_dem_has_zero_scarp_response_and_exact_shapes():
    dem = np.full((30, 40), 250.0, dtype=np.float64)
    derivatives = compute_10m_scarp_derivatives(dem, pixel_size_m=10.0)
    assert tuple(derivatives) == DERIVATIVE_KEYS
    for key, values in derivatives.items():
        assert values.shape == dem.shape
        assert values.dtype == np.float32
        assert np.isfinite(values).all()
        if key.startswith("hillshade_az"):
            assert float(values.mean()) == pytest.approx(
                np.sin(np.deg2rad(HILLSHADE_ALTITUDE_DEG)), abs=1e-5
            )
        else:
            assert float(np.max(np.abs(values))) < 1e-5, key

    stack, names = aggregate_10m_to_100m(derivatives, factor=10)
    assert stack.shape == (len(AGGREGATION_SPECS), 3, 4)
    assert len(names) == len(set(names)) == stack.shape[0]
    assert np.isfinite(stack).all()
    assert float(stack[names.index("slope_max")].max()) < 1e-5
    assert float(stack[names.index("coherence_max")].max()) < 1e-5
    assert float(stack[names.index("hillshade_contrast_max")].max()) < 1e-5


def test_nodata_is_zeroed_and_partial_blocks_stay_finite():
    dem = _ramp((40, 40), axis="col", index=14, width=2, throw=12.0)
    dem[0:10, 0:10] = np.nan
    dem[16, 15] = np.nan
    dem[5, 30] = np.inf
    derivatives = compute_10m_scarp_derivatives(dem, pixel_size_m=10.0)
    for values in derivatives.values():
        assert values.dtype == np.float32
        assert np.isfinite(values).all()
        assert float(values[0, 0]) == 0.0
        assert float(values[16, 15]) == 0.0
        assert float(values[5, 30]) == 0.0

    stack, names = aggregate_10m_to_100m(derivatives, factor=10)
    assert stack.shape == (len(names), 4, 4)
    assert stack.dtype == np.float32
    assert np.isfinite(stack).all()
    assert float(stack[:, 0, 0].max()) == 0.0
    # The ramp at columns 14:16 sits in cell column 1 and still has a scarp.
    assert _stack_value(stack, names, "slope_p95", 2, 1) > 8.0


def test_all_nodata_dem_aggregates_to_zeros():
    dem = np.full((20, 30), np.nan)
    derivatives = compute_10m_scarp_derivatives(dem, pixel_size_m=10.0)
    assert all(float(values.max()) == 0.0 for values in derivatives.values())
    stack, names = aggregate_10m_to_100m(derivatives, factor=10)
    assert stack.shape == (len(names), 2, 3)
    assert np.all(stack == 0.0)


def test_invalid_inputs_are_rejected():
    with pytest.raises(ValueError, match="2D"):
        compute_10m_scarp_derivatives(np.ones((4, 4, 2)))
    with pytest.raises(ValueError, match="pixel_size"):
        compute_10m_scarp_derivatives(np.ones((8, 8)), pixel_size_m=0.0)
    derivatives = compute_10m_scarp_derivatives(np.zeros((20, 20)))
    with pytest.raises(ValueError, match="divisible"):
        aggregate_10m_to_100m(derivatives, factor=6)
    broken = dict(derivatives)
    broken["slope_deg"] = np.zeros((10, 20), dtype=np.float32)
    with pytest.raises(ValueError, match="shapes"):
        aggregate_10m_to_100m(broken, factor=10)
    missing = dict(derivatives)
    del missing["coherence"]
    with pytest.raises(ValueError, match="coherence"):
        aggregate_10m_to_100m(missing, factor=10)
    with pytest.raises(ValueError, match="factor"):
        aggregate_10m_to_100m(derivatives, factor=0)


def test_chunk_plan_snaps_2048_and_covers_the_grid_once():
    assert snap_chunk_size(2048, 10) == 2040
    assert snap_chunk_size(10, 10) == 10
    assert snap_chunk_size(3, 10) == 10
    height, width, factor = 100, 80, 10
    chunks = list(iter_aligned_chunks(height, width, 30, factor))
    cover = np.zeros((height, width), dtype=np.int16)
    for row0, row1, col0, col1 in chunks:
        assert (row1 - row0) % factor == 0
        assert (col1 - col0) % factor == 0
        cover[row0:row1, col0:col1] += 1
    assert chunks[0] == (0, 30, 0, 30)
    assert cover.min() == 1
    assert cover.max() == 1
    with pytest.raises(ValueError, match="divisible"):
        list(iter_aligned_chunks(25, 20, 2048, 10))


def test_export_url_targets_the_public_3dep_imageserver():
    url = build_3dep_export_url(
        (243350.0, 4135550.0, 244350.0, 4136550.0),
        bbox_sr="32611",
        image_sr="32611",
        width=100,
        height=100,
    )
    assert url.startswith(THREEDDEP_EXPORT_URL + "?")
    assert "elevation.nationalmap.gov" in url
    assert "3DEPElevation/ImageServer/exportImage" in url
    assert "bboxSR=32611" in url
    assert "imageSR=32611" in url
    assert "size=100,100" in url
    assert "format=tiff" in url
    assert "pixelType=F32" in url
    assert "adjustAspectRatio=false" in url
    assert "243350.000000" in url
    with pytest.raises(ValueError, match="bbox"):
        build_3dep_export_url(
            (1.0, 1.0, 1.0, 2.0), bbox_sr="4326", image_sr="4326", width=8, height=8
        )


def test_download_tiff_retries_then_uses_the_cache(tmp_path: Path):
    module = _load_script()
    dest = tmp_path / "tiles" / "tile.tif"
    payload = b"II*\x00" + b"\x00" * 32
    delays: list[float] = []

    class _Response:
        def __init__(self, body: bytes) -> None:
            self.body = body
            self.status = 200

        def read(self) -> bytes:
            return self.body

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    class _Flaky:
        def __init__(self) -> None:
            self.calls = 0

        def __call__(self, _request, timeout=None):
            assert timeout == 5.0
            self.calls += 1
            if self.calls == 1:
                raise urllib.error.URLError("temporary outage")
            return _Response(payload)

    flaky = _Flaky()
    written = module.download_tiff(
        "https://elevation.nationalmap.gov/example",
        dest,
        retries=3,
        timeout=5.0,
        opener=flaky,
        sleeper=delays.append,
    )
    assert written == dest
    assert dest.read_bytes() == payload
    assert delays == [1.0]
    assert flaky.calls == 2

    class _Boom:
        def __call__(self, _request, timeout=None):
            raise AssertionError("cache hit must not download again")

    again = module.download_tiff(
        url="https://elevation.nationalmap.gov/example", dest=dest, opener=_Boom(), retries=2
    )
    assert again == dest

    class _Json:
        def __call__(self, _request, timeout=None):
            return _Response(b'{"error":{"message":"nope"}}')

    with pytest.raises(SystemExit, match="not a TIFF"):
        module.download_tiff(
            "https://elevation.nationalmap.gov/bad",
            tmp_path / "bad.tif",
            retries=2,
            opener=_Json(),
            sleeper=lambda _seconds: None,
        )


def test_coarser_local_dem_is_reprojected_onto_the_10m_window(tmp_path: Path):
    """A DEM that is not already on the 10 m grid takes the bilinear export path."""
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    module = _load_script()
    src_path = tmp_path / "coarse.tif"
    src_transform = from_origin(500_000, 4_500_000, 20, 20)
    data = np.arange(16, dtype=np.float32).reshape(4, 4)
    with rasterio.open(
        src_path,
        "w",
        driver="GTiff",
        width=4,
        height=4,
        count=1,
        dtype="float32",
        crs="EPSG:32611",
        transform=src_transform,
    ) as dst:
        dst.write(data, 1)
    with rasterio.open(src_path) as src:
        dest_transform = from_origin(500_000, 4_500_000, 10, 10)
        assert module._aligned_pixel(src, dest_transform, src.crs) is None
        sampled = module.sample_elevation(src, dest_transform, src.crs, 8, 8)
    assert sampled.shape == (8, 8)
    assert np.isfinite(sampled).all()
    assert float(sampled[0, 0]) == pytest.approx(0.0, abs=1e-5)
    assert float(sampled.mean()) > 0.0


def test_cli_help_lists_template_local_dem_and_dry_run():
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "--template-tif" in result.stdout
    assert "--output" in result.stdout
    assert "--local-dem" in result.stdout
    assert "--dry-run" in result.stdout
    assert "--tile-dir" in result.stdout
    assert "3DEP" in result.stdout
    assert "2048" in result.stdout


def test_cli_dry_run_writes_manifest_without_downloading(tmp_path: Path):
    rasterio = pytest.importorskip("rasterio")

    template = tmp_path / "template.tif"
    _write_template(rasterio, template, height=4, width=6, nodata_cell=None)
    output = tmp_path / "features.npy"
    tile_dir = tmp_path / "tiles"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--template-tif",
            str(template),
            "--output",
            str(output),
            "--tile-dir",
            str(tile_dir),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert not output.exists()
    assert not tile_dir.exists()
    assert "elevation.nationalmap.gov" in result.stdout
    assert "exportImage" in result.stdout
    assert "adjustAspectRatio=false" in result.stdout
    manifest = json.loads((tmp_path / "features.json").read_text(encoding="utf-8"))
    assert manifest["provenance"]["access"] == "dry-run"
    assert manifest["provenance"]["license"].lower().startswith("public domain")
    assert (
        "USGS" in manifest["provenance"]["provider"]
        or "Geological Survey" in manifest["provenance"]["provider"]
    )
    assert manifest["channel_names"] == aggregated_channel_names()
    assert manifest["channel_count"] == len(AGGREGATION_SPECS)
    assert manifest["crs_epsg"] == 32611
    assert manifest["aggregation_factor"] == 10
    assert manifest["chunk_size_requested"] == 2048
    assert manifest["chunk_size_snapped"] == 2040
    assert manifest["width"] == 6
    assert manifest["height"] == 4
    assert manifest["bbox_wgs84"][0] < manifest["bbox_wgs84"][2]
    assert manifest["bbox_wgs84"][1] < manifest["bbox_wgs84"][3]


@pytest.mark.parametrize("suffix", [".npy", ".tif"])
def test_cli_local_dem_offline_path(tmp_path: Path, suffix: str):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    cells_y, cells_x = 8, 8
    template = tmp_path / "template.tif"
    _write_template(rasterio, template, height=cells_y, width=cells_x, nodata_cell=(0, 0))
    dem_path = tmp_path / "dem10.tif"
    dem = _ramp((cells_y * 10, cells_x * 10), axis="col", index=44, width=2, throw=12.0)
    transform_10m = from_origin(500_000, 4_500_000, 10, 10)
    with rasterio.open(
        dem_path,
        "w",
        driver="GTiff",
        width=dem.shape[1],
        height=dem.shape[0],
        count=1,
        dtype="float32",
        crs="EPSG:32611",
        transform=transform_10m,
    ) as dst:
        dst.write(dem.astype(np.float32), 1)

    output = tmp_path / f"scarp{suffix}"
    tile_dir = tmp_path / "tiles"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--template-tif",
            str(template),
            "--local-dem",
            str(dem_path),
            "--output",
            str(output),
            "--tile-dir",
            str(tile_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert not tile_dir.exists()
    manifest = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
    assert manifest["provenance"]["access"] == "local-dem"
    assert "public domain" in manifest["provenance"]["license"].lower()
    assert manifest["provenance"]["service"].startswith("https://elevation.nationalmap.gov/")
    assert manifest["channel_names"] == aggregated_channel_names()
    assert manifest["crs_epsg"] == 32611
    assert manifest["source_pixel_size_m"] == pytest.approx(10.0)
    assert manifest["template_sha256"]
    assert len(manifest["provenance"]["local_dem_sha256"]) == 64
    names = manifest["channel_names"]

    if suffix == ".npy":
        stack = np.load(output)
        assert stack.shape == (len(names), cells_y, cells_x)
        assert stack.dtype == np.float32
    else:
        with rasterio.open(output) as src:
            assert src.crs is not None and src.crs.to_epsg() == 32611
            assert src.transform == from_origin(500_000, 4_500_000, 100, 100)
            assert src.count == len(names)
            assert src.descriptions[0] == names[0]
            assert src.descriptions[names.index("coherence_p95")] == "coherence_p95"
            stack = src.read()
    assert np.isfinite(stack).all()
    # Template nodata at cell (0, 0) is forced to 0 even though the DEM is finite there.
    assert float(stack[:, 0, 0].max()) == 0.0
    assert _stack_value(stack, names, "slope_p95", 4, 4) > 8.0
    assert _stack_value(stack, names, "profile_curv_p95", 4, 4) > _stack_value(
        stack, names, "profile_curv_p95", 4, 1
    )
    assert _stack_value(stack, names, "coherence_p95", 4, 4) > 0.4
    assert _stack_value(stack, names, "hillshade_contrast_p95", 4, 4) > 0.05
    assert _stack_value(stack, names, "slope_p95", 4, 1) < 0.5


def _write_template(
    rasterio, path: Path, *, height: int, width: int, nodata_cell: tuple[int, int] | None
) -> None:
    from rasterio.transform import from_origin

    grid = np.ones((height, width), dtype=np.float32)
    nodata = None
    if nodata_cell is not None:
        grid[nodata_cell] = -9999.0
        nodata = -9999.0
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=1,
        dtype="float32",
        crs="EPSG:32611",
        transform=from_origin(500_000, 4_500_000, 100, 100),
        nodata=nodata,
    ) as dst:
        dst.write(grid, 1)
