"""10 m USGS 3DEP terrain derivatives for the 100 m GEMS grid.

Pure NumPy / SciPy (``ndimage``) scarp features. Elevations are meters and
``pixel_size_m`` is the ground spacing of the DEM, so a 1/3 arc-second
(~10 m) 3DEP tile lines up with one GEMS 100 m cell as a 10×10 block.

A fault scarp a few tens of meters wide occupies only a couple of those
10 m samples. Block statistics therefore keep the upper tail (``max`` and
the 95th percentile), not only the mean: a plain mean dilutes a 20 m ramp
down to a gentle slope, while ``p95`` / ``max`` keep the break.

Non-finite DEM samples are the valid mask. They are median-filled before
filtering (a no-op when every sample is finite) and written back to 0.
Aggregated channels are finite ``float32``; a block with no finite samples
is 0.

Derivative catalog (10 m)
-------------------------
* ``slope_deg`` — Horn (1981) gradient magnitude, degrees.
* ``relief_5x5`` — local maximum minus local minimum in a 5×5 window, meters.
* ``profile_curvature`` / ``plan_curvature`` — Zevenbergen & Thorne (1987)
  profile and planform curvature, the ArcGIS polynomial-coefficient form in
  1/m (the ArcGIS ×100 display scale is not applied). Large absolute values
  are the convex crest and concave toe of a scarp.
* ``hillshade_az045/135/225/315`` — cosine of the incidence angle in ``[0, 1]``
  for sun azimuths 45°, 135°, 225°, and 315° at 35° elevation. The four
  diagonal azimuths are 90° apart, so the nearest sun is never more than 45°
  off a scarp's downhill aspect (``cos 45° ≈ 0.71``): N–S, E–W, and diagonal
  scarps all modulate at least one azimuth.
* ``hillshade_contrast`` — max minus min of those four hillshades.
* ``tpi_50m`` / ``tpi_150m`` — elevation minus the mean inside a circular
  neighborhood of that radius (topographic position index, meters).
* ``openness_pos`` / ``openness_neg`` — Yokoyama-style positive and negative
  openness over a 150 m radius, stored as degrees relative to a flat horizon
  (0 on flat ground; positive where that openness exceeds 90°).
* ``coherence`` — structure-tensor anisotropy in ``[0, 1]``. Linear scarps
  share one slope direction; isotropic hills and noise do not.

Aggregation
-----------
Signed curvature and TPI are reduced on their absolute values (``abs_p95``,
``abs_max``, ``abs_mean``, ``abs_std``) so a convex crest and a concave toe
both survive. The channel ``profile_curv_p95`` is that absolute 95th
percentile. Slope, relief, hillshade contrast, and coherence are already
non-negative and use ``max`` / ``p95`` / ``std`` / ``mean`` directly.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from urllib.parse import quote

import numpy as np
from scipy import ndimage

# Public 3DEP ImageServer export endpoint (best-available seamless DEM).
THREEDDEP_EXPORT_URL = (
    "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage"
)

HILLSHADE_AZIMUTHS_DEG: tuple[float, ...] = (45.0, 135.0, 225.0, 315.0)
HILLSHADE_ALTITUDE_DEG: float = 35.0
RELIEF_WINDOW: int = 5
TPI_RADIUS_M: tuple[float, float] = (50.0, 150.0)
OPENNESS_RADIUS_M: float = 150.0
# Eight compass looks: E, SE, S, SW, W, NW, N, NE. Row increases south.
_OPENNESS_LOOKS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
    (-1, 0),
    (-1, 1),
)
_STRUCTURE_GRAD_SIGMA: float = 1.0
_STRUCTURE_WINDOW_SIGMA: float = 3.0
_COHERENCE_EPS: float = 1e-8
_CURVATURE_DENOM_EPS: float = 1e-8
# Gradient energy below this is treated as flat so roundoff cannot look anisotropic.
_COHERENCE_ENERGY_FLOOR: float = 1e-8

DERIVATIVE_KEYS: tuple[str, ...] = (
    "slope_deg",
    "relief_5x5",
    "profile_curvature",
    "plan_curvature",
    "hillshade_az045",
    "hillshade_az135",
    "hillshade_az225",
    "hillshade_az315",
    "hillshade_contrast",
    "tpi_50m",
    "tpi_150m",
    "openness_pos",
    "openness_neg",
    "coherence",
)

# (source derivative, statistic, aggregated channel name).
# ``abs_*`` statistics run on the absolute value so either sign of a break survives.
AGGREGATION_SPECS: tuple[tuple[str, str, str], ...] = (
    ("slope_deg", "max", "slope_max"),
    ("slope_deg", "p95", "slope_p95"),
    ("slope_deg", "std", "slope_std"),
    ("slope_deg", "mean", "slope_mean"),
    ("relief_5x5", "max", "relief_max"),
    ("relief_5x5", "p95", "relief_p95"),
    ("relief_5x5", "std", "relief_std"),
    ("relief_5x5", "mean", "relief_mean"),
    ("profile_curvature", "abs_max", "profile_curv_max"),
    ("profile_curvature", "abs_p95", "profile_curv_p95"),
    ("profile_curvature", "abs_std", "profile_curv_std"),
    ("profile_curvature", "abs_mean", "profile_curv_mean"),
    ("plan_curvature", "abs_max", "plan_curv_max"),
    ("plan_curvature", "abs_p95", "plan_curv_p95"),
    ("plan_curvature", "abs_std", "plan_curv_std"),
    ("plan_curvature", "abs_mean", "plan_curv_mean"),
    ("hillshade_contrast", "max", "hillshade_contrast_max"),
    ("hillshade_contrast", "p95", "hillshade_contrast_p95"),
    ("hillshade_contrast", "std", "hillshade_contrast_std"),
    ("hillshade_contrast", "mean", "hillshade_contrast_mean"),
    ("hillshade_az045", "mean", "hillshade_az045_mean"),
    ("hillshade_az135", "mean", "hillshade_az135_mean"),
    ("hillshade_az225", "mean", "hillshade_az225_mean"),
    ("hillshade_az315", "mean", "hillshade_az315_mean"),
    ("tpi_50m", "abs_p95", "tpi_50m_p95"),
    ("tpi_50m", "std", "tpi_50m_std"),
    ("tpi_50m", "abs_mean", "tpi_50m_mean"),
    ("tpi_150m", "abs_p95", "tpi_150m_p95"),
    ("tpi_150m", "std", "tpi_150m_std"),
    ("tpi_150m", "abs_mean", "tpi_150m_mean"),
    ("openness_pos", "p95", "openness_pos_p95"),
    ("openness_pos", "std", "openness_pos_std"),
    ("openness_pos", "mean", "openness_pos_mean"),
    ("openness_neg", "p95", "openness_neg_p95"),
    ("openness_neg", "std", "openness_neg_std"),
    ("openness_neg", "mean", "openness_neg_mean"),
    ("coherence", "max", "coherence_max"),
    ("coherence", "p95", "coherence_p95"),
    ("coherence", "std", "coherence_std"),
    ("coherence", "mean", "coherence_mean"),
)

_REDUCERS = ("max", "p95", "std", "mean", "abs_max", "abs_p95", "abs_std", "abs_mean")


def aggregated_channel_names() -> list[str]:
    """Channel names emitted by :func:`aggregate_10m_to_100m`, in stack order."""
    return [name for _, _, name in AGGREGATION_SPECS]


def compute_10m_scarp_derivatives(
    dem_10m: np.ndarray,
    pixel_size_m: float = 10.0,
) -> dict[str, np.ndarray]:
    """NaN-safe 10 m scarp derivatives.

    Parameters
    ----------
    dem_10m:
        2D elevation grid in meters. Non-finite samples are nodata.
    pixel_size_m:
        Ground spacing of one pixel, in meters. Square pixels are assumed.

    Returns
    -------
    dict
        One finite ``float32`` map per :data:`DERIVATIVE_KEYS`, same shape as
        ``dem_10m``. Nodata pixels are 0.
    """
    filled, valid = _finite_filled(dem_10m)
    pixel = _positive_pixel_size(pixel_size_m)

    dzdx, dzdy_north = _horn_gradients(filled, pixel)
    slope = np.degrees(np.arctan(np.hypot(dzdx, dzdy_north)))
    relief = _local_relief(filled, RELIEF_WINDOW)
    profile, plan = _curvatures(filled, pixel)
    hillshades = [
        _hillshade(dzdx, dzdy_north, azimuth_deg=azimuth, altitude_deg=HILLSHADE_ALTITUDE_DEG)
        for azimuth in HILLSHADE_AZIMUTHS_DEG
    ]
    hillshade_stack = np.stack(hillshades, axis=0)
    contrast = hillshade_stack.max(axis=0) - hillshade_stack.min(axis=0)
    radius_50 = _radius_px(TPI_RADIUS_M[0], pixel)
    radius_150 = _radius_px(TPI_RADIUS_M[1], pixel)
    tpi_50 = _tpi(filled, radius_50)
    tpi_150 = _tpi(filled, radius_150)
    openness_pos, openness_neg = _openness(filled, _radius_px(OPENNESS_RADIUS_M, pixel), pixel)
    coherence = _structure_coherence(filled)

    raw = {
        "slope_deg": slope,
        "relief_5x5": relief,
        "profile_curvature": profile,
        "plan_curvature": plan,
        "hillshade_az045": hillshades[0],
        "hillshade_az135": hillshades[1],
        "hillshade_az225": hillshades[2],
        "hillshade_az315": hillshades[3],
        "hillshade_contrast": contrast,
        "tpi_50m": tpi_50,
        "tpi_150m": tpi_150,
        "openness_pos": openness_pos,
        "openness_neg": openness_neg,
        "coherence": coherence,
    }
    missing = [key for key in DERIVATIVE_KEYS if key not in raw]
    if missing:
        raise RuntimeError(f"internal derivative catalog drift: {missing}")
    return {key: _finalize(raw[key], valid) for key in DERIVATIVE_KEYS}


def aggregate_10m_to_100m(
    derivatives_10m: dict[str, np.ndarray],
    factor: int = 10,
) -> tuple[np.ndarray, list[str]]:
    """Block-aggregate 10 m derivatives onto the 100 m GEMS cell.

    Parameters
    ----------
    derivatives_10m:
        Maps from :func:`compute_10m_scarp_derivatives`. Every source named in
        :data:`AGGREGATION_SPECS` must be present, finite or not, and share
        one 2D shape. Spatial size must be divisible by ``factor``.
    factor:
        Linear aggregation factor. ``10`` turns 10 m pixels into 100 m cells.

    Returns
    -------
    tuple
        ``(stack, names)`` where ``stack`` is ``float32`` of shape
        ``(C_out, H / factor, W / factor)``, every value finite, and ``names``
        is the channel order (see :func:`aggregated_channel_names`).
    """
    block = _positive_factor(factor)
    if not isinstance(derivatives_10m, dict) or not derivatives_10m:
        raise ValueError("derivatives_10m must be a non-empty dict of 2D arrays")
    missing = [key for key, _, _ in AGGREGATION_SPECS if key not in derivatives_10m]
    if missing:
        raise ValueError(f"derivatives_10m is missing {missing}")
    unknown = [stat for _, stat, _ in AGGREGATION_SPECS if stat not in _REDUCERS]
    if unknown:
        raise RuntimeError(f"internal aggregation catalog drift: {unknown}")

    arrays = {key: np.asarray(derivatives_10m[key], dtype=np.float64) for key in _unique_sources()}
    shapes = {key: array.shape for key, array in arrays.items()}
    shape = next(iter(shapes.values()))
    if len(shape) != 2:
        raise ValueError(f"derivatives must be 2D, got shapes {shapes}")
    if any(other != shape for other in shapes.values()):
        raise ValueError(f"derivative shapes differ: {shapes}")
    height, width = shape
    if height % block or width % block:
        raise ValueError(
            f"spatial shape {(height, width)} is not divisible by factor {block}; "
            "crop to a whole number of output cells before aggregating"
        )

    planes = [_block_reduce(arrays[source], block, stat) for source, stat, _ in AGGREGATION_SPECS]
    stack = np.stack(planes, axis=0).astype(np.float32, copy=False)
    np.nan_to_num(stack, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return stack, aggregated_channel_names()


def scarp_features_100m(
    dem_10m: np.ndarray,
    pixel_size_m: float = 10.0,
    factor: int = 10,
) -> tuple[np.ndarray, list[str]]:
    """Compute 10 m derivatives and aggregate them in one call."""
    derivatives = compute_10m_scarp_derivatives(dem_10m, pixel_size_m=pixel_size_m)
    return aggregate_10m_to_100m(derivatives, factor=factor)


def snap_chunk_size(chunk: int, factor: int) -> int:
    """Round a requested tile size down to a whole number of output cells.

    A 2048-pixel export snapped with ``factor=10`` is 2040, so every 10 m
    sample belongs to exactly one 100 m GEMS cell. Requests smaller than one
    cell become one cell.
    """
    block = _positive_factor(factor)
    if isinstance(chunk, bool) or not isinstance(chunk, (int, np.integer)):
        raise TypeError("chunk must be a positive integer")
    size = int(chunk)
    if size <= 0:
        raise ValueError("chunk must be a positive integer")
    if size < block:
        return block
    return (size // block) * block


def iter_aligned_chunks(
    height: int,
    width: int,
    chunk: int,
    factor: int,
) -> Iterator[tuple[int, int, int, int]]:
    """Yield ``(row0, row1, col0, col1)`` tiles on a factor-aligned 10 m grid.

    Tiles cover ``[0, height) × [0, width)`` exactly once. ``height`` and
    ``width`` must be divisible by ``factor``.
    """
    block = _positive_factor(factor)
    if isinstance(height, bool) or isinstance(width, bool):
        raise TypeError("height and width must be non-negative integers")
    if not isinstance(height, (int, np.integer)) or not isinstance(width, (int, np.integer)):
        raise TypeError("height and width must be non-negative integers")
    rows = int(height)
    cols = int(width)
    if rows < 0 or cols < 0:
        raise ValueError("height and width must be non-negative")
    if rows % block or cols % block:
        raise ValueError(
            f"grid {(rows, cols)} is not divisible by factor {block}; "
            "the 10 m grid has to be an integer number of 100 m cells"
        )
    step = snap_chunk_size(int(chunk), block)
    for row0 in range(0, rows, step):
        row1 = min(rows, row0 + step)
        for col0 in range(0, cols, step):
            col1 = min(cols, col0 + step)
            yield row0, row1, col0, col1


def derivative_halo_px(pixel_size_m: float) -> int:
    """Context, in pixels, required around a tile before derivatives are cropped.

    The 150 m openness / TPI radius dominates. A few extra pixels cover the
    5×5 relief window and the structure-tensor Gaussian.
    """
    pixel = _positive_pixel_size(pixel_size_m)
    radius = _radius_px(max(TPI_RADIUS_M[1], OPENNESS_RADIUS_M), pixel)
    return int(radius + 4)


def build_3dep_export_url(
    bbox: tuple[float, float, float, float],
    *,
    bbox_sr: str,
    image_sr: str,
    width: int,
    height: int,
) -> str:
    """Build a 3DEP ``exportImage`` URL for one tiled request.

    ``bbox`` is ``(xmin, ymin, xmax, ymax)`` in ``bbox_sr``. ``width`` and
    ``height`` are the requested raster size. ``adjustAspectRatio=false`` so
    the server keeps that exact size and the pixels land on the GEMS grid.
    """
    if len(bbox) != 4:
        raise ValueError("bbox must be (xmin, ymin, xmax, ymax)")
    xmin, ymin, xmax, ymax = (float(value) for value in bbox)
    if not all(np.isfinite(value) for value in (xmin, ymin, xmax, ymax)):
        raise ValueError("bbox values must be finite")
    if xmax <= xmin or ymax <= ymin:
        raise ValueError("bbox must have positive width and height")
    if isinstance(width, bool) or isinstance(height, bool):
        raise TypeError("width and height must be positive integers")
    if not isinstance(width, (int, np.integer)) or not isinstance(height, (int, np.integer)):
        raise TypeError("width and height must be positive integers")
    if int(width) <= 0 or int(height) <= 0:
        raise ValueError("width and height must be positive integers")
    if not str(bbox_sr).strip() or not str(image_sr).strip():
        raise ValueError("bbox_sr and image_sr must be non-empty")

    def _coord(value: float) -> str:
        return format(value, ".6f")

    query = "&".join(
        (
            "bbox="
            + quote(f"{_coord(xmin)},{_coord(ymin)},{_coord(xmax)},{_coord(ymax)}", safe=","),
            "bboxSR=" + quote(str(bbox_sr), safe=""),
            "imageSR=" + quote(str(image_sr), safe=""),
            "size=" + quote(f"{int(width)},{int(height)}", safe=","),
            "format=tiff",
            "pixelType=F32",
            "interpolation=RSP_BilinearInterpolation",
            "adjustAspectRatio=false",
            "f=image",
        )
    )
    return f"{THREEDDEP_EXPORT_URL}?{query}"


def _unique_sources() -> tuple[str, ...]:
    seen: list[str] = []
    for source, _, _ in AGGREGATION_SPECS:
        if source not in seen:
            seen.append(source)
    return tuple(seen)


def _positive_pixel_size(pixel_size_m: float) -> float:
    try:
        pixel = float(pixel_size_m)
    except (TypeError, ValueError) as exc:
        raise ValueError("pixel_size_m must be a finite positive number") from exc
    if not np.isfinite(pixel) or pixel <= 0:
        raise ValueError("pixel_size_m must be a finite positive number")
    return pixel


def _positive_factor(factor: int) -> int:
    if isinstance(factor, bool) or not isinstance(factor, (int, np.integer)):
        raise TypeError("factor must be a positive integer")
    block = int(factor)
    if block <= 0:
        raise ValueError("factor must be a positive integer")
    return block


def _radius_px(radius_m: float, pixel_size_m: float) -> int:
    return max(1, round(float(radius_m) / pixel_size_m))


def _finite_filled(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(median-filled float64 image, finite mask)``."""
    values = np.asarray(arr, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"expected a 2D DEM, got shape {values.shape}")
    if values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError(f"DEM shape {values.shape} is empty")
    valid = np.isfinite(values)
    if valid.all():
        return values, valid
    filled = values.copy()
    if valid.any():
        filled[~valid] = float(np.median(values[valid]))
    else:
        filled[~valid] = 0.0
    return filled, valid


def _finalize(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Cast to finite float32 and zero every non-valid pixel."""
    out = np.array(values, dtype=np.float32, copy=True)
    if not valid.all():
        np.copyto(out, 0.0, where=~valid)
    np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return out


def _horn_gradients(z: np.ndarray, pixel_size_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Horn gradients ``(dz/d east, dz/d north)`` in rise/run.

    ``correlate`` applies the kernel as written. Geographic north is the
    decreasing-row direction on a north-up grid, so the northward derivative
    flips the southward kernel.
    """
    scale = 8.0 * pixel_size_m
    kernel_east = np.array([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / scale
    kernel_south = np.array([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]) / scale
    dzdx = ndimage.correlate(z, kernel_east, mode="reflect")
    dzdy_north = -ndimage.correlate(z, kernel_south, mode="reflect")
    return dzdx, dzdy_north


def _local_relief(z: np.ndarray, size: int) -> np.ndarray:
    high = ndimage.maximum_filter(z, size=size, mode="reflect")
    low = ndimage.minimum_filter(z, size=size, mode="reflect")
    return high - low


def _curvatures(z: np.ndarray, pixel_size_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Zevenbergen & Thorne profile and planform curvature (1/m)."""
    length = float(pixel_size_m)
    length_sq = length * length
    # Polynomial coefficients D, E, F, G, H as defined by ArcGIS / Z&T.
    d_kernel = np.array([[0.0, 0.0, 0.0], [0.5, -1.0, 0.5], [0.0, 0.0, 0.0]]) / length_sq
    e_kernel = np.array([[0.0, 0.5, 0.0], [0.0, -1.0, 0.0], [0.0, 0.5, 0.0]]) / length_sq
    f_kernel = np.array([[-1.0, 0.0, 1.0], [0.0, 0.0, 0.0], [1.0, 0.0, -1.0]]) / (4.0 * length_sq)
    g_kernel = np.array([[0.0, 0.0, 0.0], [-0.5, 0.0, 0.5], [0.0, 0.0, 0.0]]) / length
    # H = (Z2 - Z8) / (2 L); Z2 is north (row - 1) on a north-up grid.
    h_kernel = np.array([[0.0, 0.5, 0.0], [0.0, 0.0, 0.0], [0.0, -0.5, 0.0]]) / length
    coeff_d = ndimage.correlate(z, d_kernel, mode="reflect")
    coeff_e = ndimage.correlate(z, e_kernel, mode="reflect")
    coeff_f = ndimage.correlate(z, f_kernel, mode="reflect")
    coeff_g = ndimage.correlate(z, g_kernel, mode="reflect")
    coeff_h = ndimage.correlate(z, h_kernel, mode="reflect")
    denom = coeff_g * coeff_g + coeff_h * coeff_h
    usable = denom > _CURVATURE_DENOM_EPS
    profile = np.zeros(z.shape, dtype=np.float64)
    plan = np.zeros(z.shape, dtype=np.float64)
    np.divide(
        -2.0
        * (coeff_d * coeff_g * coeff_g + coeff_e * coeff_h * coeff_h + coeff_f * coeff_g * coeff_h),
        denom,
        out=profile,
        where=usable,
    )
    np.divide(
        2.0
        * (coeff_d * coeff_h * coeff_h + coeff_e * coeff_g * coeff_g - coeff_f * coeff_g * coeff_h),
        denom,
        out=plan,
        where=usable,
    )
    return profile, plan


def _hillshade(
    dzdx: np.ndarray,
    dzdy_north: np.ndarray,
    *,
    azimuth_deg: float,
    altitude_deg: float,
) -> np.ndarray:
    """Incidence-cosine hillshade in ``[0, 1]``.

    Aspect is the compass bearing of the downhill direction (0° north, 90°
    east). Flat ground returns ``sin(altitude)`` for every azimuth, so
    directional contrast is exactly 0 there.
    """
    slope = np.arctan(np.hypot(dzdx, dzdy_north))
    aspect = np.arctan2(-dzdx, -dzdy_north)
    altitude = np.deg2rad(float(altitude_deg))
    azimuth = np.deg2rad(float(azimuth_deg))
    shaded = np.sin(altitude) * np.cos(slope) + np.cos(altitude) * np.sin(slope) * np.cos(
        azimuth - aspect
    )
    return np.clip(shaded, 0.0, 1.0)


def _disk_mean(z: np.ndarray, radius_px: int) -> np.ndarray:
    radius = int(radius_px)
    offsets = np.arange(-radius, radius + 1)
    yy, xx = np.meshgrid(offsets, offsets, indexing="ij")
    footprint = ((yy * yy + xx * xx) <= radius * radius).astype(np.float64)
    kernel = footprint / footprint.sum()
    return ndimage.convolve(z, kernel, mode="reflect")


def _tpi(z: np.ndarray, radius_px: int) -> np.ndarray:
    return z - _disk_mean(z, radius_px)


def _sample_offset(z: np.ndarray, row_off: int, col_off: int) -> np.ndarray:
    """Nearest-edge sample of ``z`` at a fixed integer offset."""
    if row_off == 0 and col_off == 0:
        return z
    height, width = z.shape
    rows = np.clip(np.arange(height) + int(row_off), 0, height - 1)
    cols = np.clip(np.arange(width) + int(col_off), 0, width - 1)
    return z[rows[:, None], cols[None, :]]


def _openness(
    z: np.ndarray,
    radius_px: int,
    pixel_size_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Positive and negative openness relative to a flat 90° horizon, in degrees.

    Along each of eight directions the elevation angle to every sample out to
    ``radius_px`` is ``atan((z_neighbor - z) / distance)``. Positive openness
    uses the maximum angle (highest horizon); negative openness uses the
    minimum angle (lowest horizon). Both are reported as degrees minus 90, so
    flat terrain is 0, ridges raise positive openness, and valleys raise
    negative openness.
    """
    positive_sum = np.zeros(z.shape, dtype=np.float64)
    negative_sum = np.zeros(z.shape, dtype=np.float64)
    half_pi = 0.5 * np.pi
    for row_step, col_step in _OPENNESS_LOOKS:
        step_length = float(pixel_size_m) * float(np.hypot(row_step, col_step))
        highest = np.full(z.shape, -np.inf, dtype=np.float64)
        lowest = np.full(z.shape, np.inf, dtype=np.float64)
        for step in range(1, int(radius_px) + 1):
            neighbor = _sample_offset(z, row_step * step, col_step * step)
            angle = np.arctan((neighbor - z) / (step_length * step))
            np.maximum(highest, angle, out=highest)
            np.minimum(lowest, angle, out=lowest)
        positive_sum += half_pi - highest
        negative_sum += half_pi + lowest
    count = float(len(_OPENNESS_LOOKS))
    positive = np.degrees(positive_sum / count) - 90.0
    negative = np.degrees(negative_sum / count) - 90.0
    return positive, negative


def _gaussian_derivative(image: np.ndarray, sigma: float, axis: int) -> np.ndarray:
    """First Gaussian derivative along ``axis``, with truncation bias removed."""
    order = [0, 0]
    order[axis] = 1
    orders = (order[0], order[1])
    raw = ndimage.gaussian_filter(image, sigma=float(sigma), order=orders, mode="reflect")
    bias = float(
        ndimage.gaussian_filter(
            np.ones((1, 1), dtype=np.float64),
            sigma=float(sigma),
            order=orders,
            mode="reflect",
        )[0, 0]
    )
    if bias == 0.0:
        return raw
    smooth = ndimage.gaussian_filter(image, sigma=float(sigma), mode="reflect")
    return raw - bias * smooth


def _structure_coherence(z: np.ndarray) -> np.ndarray:
    """Structure-tensor coherence in ``[0, 1]`` (0 isotropic or flat, 1 linear)."""
    gx = _gaussian_derivative(z, _STRUCTURE_GRAD_SIGMA, axis=1)
    gy = _gaussian_derivative(z, _STRUCTURE_GRAD_SIGMA, axis=0)
    window = _STRUCTURE_WINDOW_SIGMA
    jxx = ndimage.gaussian_filter(gx * gx, sigma=window, mode="reflect")
    jyy = ndimage.gaussian_filter(gy * gy, sigma=window, mode="reflect")
    jxy = ndimage.gaussian_filter(gx * gy, sigma=window, mode="reflect")
    trace = jxx + jyy
    det = jxx * jyy - jxy * jxy
    disc = np.sqrt(np.maximum(trace * trace - 4.0 * det, 0.0))
    lambda1 = np.maximum(0.5 * (trace + disc), 0.0)
    lambda2 = np.maximum(0.5 * (trace - disc), 0.0)
    energy = lambda1 + lambda2
    coherence = ((lambda1 - lambda2) / (energy + _COHERENCE_EPS)) ** 2
    coherence = np.where(energy > _COHERENCE_ENERGY_FLOOR, coherence, 0.0)
    return np.clip(coherence, 0.0, 1.0)


def _block_reduce(values: np.ndarray, factor: int, statistic: str) -> np.ndarray:
    """NaN-safe block statistic. Empty blocks become 0."""
    height, width = values.shape
    n_row = height // factor
    n_col = width // factor
    blocks = values.reshape(n_row, factor, n_col, factor)
    samples = blocks.transpose(0, 2, 1, 3).reshape(n_row, n_col, factor * factor)
    data = np.abs(samples) if statistic.startswith("abs_") else samples
    reducer = statistic.removeprefix("abs_")
    finite = np.isfinite(data)
    cleaned = np.where(finite, data, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        if reducer == "max":
            reduced = np.nanmax(cleaned, axis=-1)
        elif reducer == "mean":
            reduced = np.nanmean(cleaned, axis=-1)
        elif reducer == "std":
            reduced = np.nanstd(cleaned, axis=-1)
        elif reducer == "p95":
            reduced = np.nanpercentile(cleaned, 95.0, axis=-1)
        else:
            raise ValueError(f"unknown aggregation statistic {statistic!r}")
    reduced = np.where(finite.any(axis=-1), reduced, 0.0)
    reduced = np.nan_to_num(reduced, nan=0.0, posinf=0.0, neginf=0.0)
    return reduced.astype(np.float32, copy=False)
