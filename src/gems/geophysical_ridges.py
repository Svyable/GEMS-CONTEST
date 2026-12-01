"""Blakely–Simpson ridges of a gravity or magnetic potential field.

USGS potential-field practice (Blakely & Simpson, 1986; Grauch & Cordell,
1987) maps near-vertical contacts by the horizontal gradient magnitude (HGM)

    HGM = sqrt((df/dx)^2 + (df/dy)^2)

of a Bouguer-gravity or reduced-to-pole magnetic grid. A node is a ridge crest
where that HGM is a strict local maximum along one or more of the four
principal directions of its 8-neighborhood (N–S, E–W, NE–SW, NW–SE). The count
of those directions is the Blakely–Simpson score, an integer in ``0..4``.
Score ``>= 2`` is the ridge set used for the GEMS 3-pixel triangular decay.

The tilt derivative (Miller & Singh, 1994) is

    TDR = atan2(df/dz, HGM),

with ``df/dz`` from the wavenumber filter ``|k|`` (the z-derivative of upward
continuation at the observation plane, z positive toward the sources). TDR is
positive over a source and changes sign across the contact, so the
zero-crossing map is an edge indicator for concealed basin-bounding faults.

Every returned array is finite ``float32``. Non-finite input samples are
filled from the nearest finite sample, blended with a short Gaussian so the
FFT does not see a hard hole, and then written as 0 in the stack.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

# (name, neighbor A offset (row, col), neighbor B offset). The center is a
# directional maximum when it is strictly greater than both neighbors.
_DIRECTIONS: tuple[tuple[str, tuple[int, int], tuple[int, int]], ...] = (
    ("ns", (-1, 0), (1, 0)),
    ("ew", (0, -1), (0, 1)),
    ("nesw", (-1, 1), (1, -1)),
    ("nwse", (-1, -1), (1, 1)),
)

DEFAULT_SIGMAS: tuple[float, ...] = (1.0, 2.5)
RIDGE_MIN_SCORE = 2
DECAY_RADIUS_PX = 3.0
_FILL_SIGMA = 1.5


def sigma_tag(sigma: float) -> str:
    """Filesystem-safe tag for a smoothing scale, e.g. ``2.5`` -> ``2p5``."""
    text = f"{float(sigma):g}"
    return text.replace(".", "p").replace("-", "m")


def channel_names(
    sigmas: Sequence[float] = DEFAULT_SIGMAS,
    prefix: str = "",
) -> tuple[str, ...]:
    """Channel order produced by :func:`potential_field_ridge_stack`."""
    names: list[str] = []
    for sigma in sigmas:
        tag = sigma_tag(float(sigma))
        names.extend(
            [
                f"{prefix}hgm_sigma{tag}",
                f"{prefix}bs_score_sigma{tag}",
                f"{prefix}bs_prominence_sigma{tag}",
                f"{prefix}ridge_decay_sigma{tag}",
            ]
        )
    names.extend(
        [
            f"{prefix}vertical_derivative",
            f"{prefix}tdr",
            f"{prefix}tdr_zero_crossing",
        ]
    )
    return tuple(names)


def fill_nans_smooth(
    values: np.ndarray,
    smooth_sigma: float = _FILL_SIGMA,
) -> tuple[np.ndarray, np.ndarray]:
    """Nearest-fill non-finite samples and blend the hole with a Gaussian.

    Returns ``(filled, valid)``. ``valid`` is the original finite mask.
    Finite input samples are unchanged. A grid with no finite samples becomes
    zeros.
    """
    field = np.asarray(values, dtype=np.float64)
    if field.ndim != 2:
        raise ValueError(f"potential-field grid must be 2D, got shape {field.shape}")
    valid = np.isfinite(field)
    if valid.all():
        return field.copy(), valid
    if not valid.any():
        return np.zeros(field.shape, dtype=np.float64), valid
    _distance, indices = distance_transform_edt(~valid, return_indices=True)
    nearest = field[tuple(indices)]
    if smooth_sigma > 0:
        blurred = gaussian_filter(nearest, sigma=float(smooth_sigma), mode="nearest")
        filled = np.where(valid, field, blurred)
    else:
        filled = np.where(valid, field, nearest)
    return filled, valid


def horizontal_gradient_magnitude(
    field: np.ndarray,
    sigma: float = 1.0,
    pixel_size: float = 1.0,
) -> np.ndarray:
    """HGM of a finite 2D field after a Gaussian of ``sigma`` pixels.

    ``sigma <= 0`` skips the blur. Derivatives are central differences in
    ``pixel_size`` map units (1 = pixel units).
    """
    grid = np.asarray(field, dtype=np.float64)
    if grid.ndim != 2:
        raise ValueError("field must be 2D")
    if not np.isfinite(pixel_size) or pixel_size <= 0:
        raise ValueError("pixel_size must be finite and positive")
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be finite and >= 0")
    smooth = gaussian_filter(grid, sigma=float(sigma), mode="nearest") if sigma > 0 else grid
    gy, gx = np.gradient(smooth, float(pixel_size), float(pixel_size))
    return np.hypot(gx, gy)


def blakely_simpson_ridges(hgm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """8-neighbor Blakely–Simpson score and directional prominence.

    Score at a pixel is how many of the four principal directions have the
    center HGM strictly above both directional neighbors (an integer ``0..4``).
    A neighbor that would fall outside the grid does not count: the missing
    sample is treated as ``+inf``, so the border cannot invent a ridge.

    Prominence is the sum, over those four directions, of the positive excess

        max(min(HGM[c] - HGM[c-d], HGM[c] - HGM[c+d]), 0).

    Both arrays are finite ``float64`` with the score stored as a float.
    """
    grid = np.asarray(hgm, dtype=np.float64)
    if grid.ndim != 2:
        raise ValueError("hgm must be 2D")
    if not np.all(np.isfinite(grid)):
        raise ValueError("hgm must be finite; fill non-finite samples first")
    # +inf padding: a comparison that leaves the array cannot be a maximum.
    padded = np.pad(grid, 1, mode="constant", constant_values=np.inf)
    score = np.zeros(grid.shape, dtype=np.float64)
    prominence = np.zeros(grid.shape, dtype=np.float64)
    for _name, (dy1, dx1), (dy2, dx2) in _DIRECTIONS:
        neighbor_a = padded[1 + dy1 : 1 + dy1 + grid.shape[0], 1 + dx1 : 1 + dx1 + grid.shape[1]]
        neighbor_b = padded[1 + dy2 : 1 + dy2 + grid.shape[0], 1 + dx2 : 1 + dx2 + grid.shape[1]]
        excess = np.minimum(grid - neighbor_a, grid - neighbor_b)
        is_peak = excess > 0.0
        score += is_peak.astype(np.float64)
        prominence += np.maximum(excess, 0.0)
    return score, prominence


def ridge_distance_decay(
    score: np.ndarray,
    min_score: int = RIDGE_MIN_SCORE,
    radius_px: float = DECAY_RADIUS_PX,
) -> np.ndarray:
    """Triangular decay ``max(1 - dist/radius, 0)`` from ridge pixels.

    Ridge pixels are those with ``score >= min_score``. They receive 1. Pixels
    at Euclidean distance ``>= radius_px`` receive 0. An empty ridge set is an
    all-zero map.
    """
    peaks = np.asarray(score)
    if peaks.ndim != 2:
        raise ValueError("score must be 2D")
    if min_score < 0:
        raise ValueError("min_score must be >= 0")
    if not np.isfinite(radius_px) or radius_px <= 0:
        raise ValueError("radius_px must be finite and positive")
    ridge = peaks >= float(min_score)
    if not np.any(ridge):
        return np.zeros(peaks.shape, dtype=np.float64)
    distance = distance_transform_edt(~ridge)
    return np.maximum(1.0 - distance / float(radius_px), 0.0)


def vertical_derivative_fft(
    field: np.ndarray,
    pixel_size: float = 1.0,
    pad_px: int | None = None,
) -> np.ndarray:
    """First vertical derivative via the ``|k|`` Fourier multiplier.

    The field is reflect-padded and cosine-tapered in the pad so the periodic
    FFT does not wrap the survey edges. The multiplier ``|k|`` is the
    derivative, at the observation plane, of the upward-continuation factor
    ``exp(-|k| z)`` with z positive toward the sources. A constant field
    returns (numerical) zeros. The input must already be finite.
    """
    grid = np.asarray(field, dtype=np.float64)
    if grid.ndim != 2:
        raise ValueError("field must be 2D")
    if not np.all(np.isfinite(grid)):
        raise ValueError("field must be finite before the FFT")
    if not np.isfinite(pixel_size) or pixel_size <= 0:
        raise ValueError("pixel_size must be finite and positive")
    height, width = grid.shape
    if pad_px is None:
        pad_px = max(16, max(height, width) // 4)
    pad_px = int(pad_px)
    if pad_px < 0:
        raise ValueError("pad_px must be >= 0")
    if pad_px == 0 or height < 2 or width < 2:
        padded = grid
        pad_px = 0
    else:
        padded = np.pad(grid, pad_px, mode="reflect")
    padded_h, padded_w = padded.shape
    work = padded - float(np.mean(padded))
    if pad_px > 0:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, pad_px, endpoint=False)))
        taper = np.ones((padded_h, padded_w), dtype=np.float64)
        taper[:pad_px, :] *= ramp[:, None]
        taper[-pad_px:, :] *= ramp[::-1, None]
        taper[:, :pad_px] *= ramp[None, :]
        taper[:, -pad_px:] *= ramp[::-1][None, :]
        work = work * taper
    spectrum = np.fft.fft2(work)
    ky = 2.0 * np.pi * np.fft.fftfreq(padded_h, d=float(pixel_size))
    kx = 2.0 * np.pi * np.fft.fftfreq(padded_w, d=float(pixel_size))
    wavenumber = np.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)
    derivative = np.fft.ifft2(spectrum * wavenumber).real
    if pad_px == 0:
        return derivative
    return derivative[pad_px : pad_px + height, pad_px : pad_px + width]


def tilt_derivative(vertical: np.ndarray, hgm: np.ndarray) -> np.ndarray:
    """``atan2(df/dz, HGM)`` in radians, in ``(-pi, pi]``."""
    dz = np.asarray(vertical, dtype=np.float64)
    horizontal = np.asarray(hgm, dtype=np.float64)
    if dz.shape != horizontal.shape:
        raise ValueError("vertical derivative and HGM must share a shape")
    return np.arctan2(dz, horizontal)


def tdr_zero_crossings(tdr: np.ndarray) -> np.ndarray:
    """1 where TDR changes sign across a 4-connected neighbor, else 0.

    A sample that is exactly 0 next to a non-zero sample is on the contour.
    Comparisons stay inside the array: the border is not paired with a fake 0.
    """
    grid = np.asarray(tdr, dtype=np.float64)
    if grid.ndim != 2:
        raise ValueError("tdr must be 2D")
    edge = np.zeros(grid.shape, dtype=bool)
    pairs = (
        (grid[:, 1:], grid[:, :-1], np.s_[:, 1:], np.s_[:, :-1]),
        (grid[1:, :], grid[:-1, :], np.s_[1:, :], np.s_[:-1, :]),
    )
    for left, right, left_slice, right_slice in pairs:
        cross = (left * right < 0.0) | ((left == 0.0) & (right != 0.0)) | (
            (right == 0.0) & (left != 0.0)
        )
        edge[left_slice] |= cross
        edge[right_slice] |= cross
    return edge.astype(np.float64)


def _as_finite_f32(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = np.asarray(values, dtype=np.float32)
    out = np.where(valid, out, np.float32(0.0))
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def potential_field_ridge_stack(
    grid: np.ndarray,
    sigmas: Sequence[float] = DEFAULT_SIGMAS,
    pixel_size: float = 1.0,
    tdr_sigma: float | None = None,
    min_score: int = RIDGE_MIN_SCORE,
    decay_radius_px: float = DECAY_RADIUS_PX,
) -> np.ndarray:
    """Finite float32 ridge stack for one potential-field grid.

    Layout matches :func:`channel_names`. HGM, Blakely–Simpson score,
    prominence, and 3 px decay are computed at each ``sigmas`` entry. The
    vertical derivative, tilt derivative, and TDR zero-crossing use one
    smoothing scale, ``tdr_sigma`` (default: the first sigma, or 1 px).
    Shape is ``(C, H, W)``.
    """
    if not sigmas:
        raise ValueError("sigmas must contain at least one scale")
    scales = tuple(float(sigma) for sigma in sigmas)
    for sigma in scales:
        if not np.isfinite(sigma) or sigma < 0:
            raise ValueError(f"sigma must be finite and >= 0, got {sigma}")
    filled, valid = fill_nans_smooth(np.asarray(grid, dtype=np.float64))
    channels: list[np.ndarray] = []
    for sigma in scales:
        hgm = horizontal_gradient_magnitude(filled, sigma=sigma, pixel_size=pixel_size)
        score, prominence = blakely_simpson_ridges(hgm)
        decay = ridge_distance_decay(score, min_score=min_score, radius_px=decay_radius_px)
        channels.extend([hgm, score, prominence, decay])

    tilt_sigma = scales[0] if tdr_sigma is None else float(tdr_sigma)
    if not np.isfinite(tilt_sigma) or tilt_sigma < 0:
        raise ValueError("tdr_sigma must be finite and >= 0")
    smooth = (
        gaussian_filter(filled, sigma=tilt_sigma, mode="nearest") if tilt_sigma > 0 else filled
    )
    dz = vertical_derivative_fft(smooth, pixel_size=pixel_size)
    hgm_tilt = horizontal_gradient_magnitude(smooth, sigma=0.0, pixel_size=pixel_size)
    tdr = tilt_derivative(dz, hgm_tilt)
    crossings = tdr_zero_crossings(tdr)
    channels.extend([dz, tdr, crossings])

    stacked = np.stack([_as_finite_f32(channel, valid) for channel in channels], axis=0)
    return np.ascontiguousarray(stacked, dtype=np.float32)


def stack_potential_fields(
    fields: Sequence[tuple[str, np.ndarray]],
    sigmas: Sequence[float] = DEFAULT_SIGMAS,
    pixel_size: float = 1.0,
    tdr_sigma: float | None = None,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Concatenate per-field ridge stacks. Each name is used as a prefix.

    Prefixes get a trailing underscore when missing, so ``gravity`` becomes
    ``gravity_hgm_sigma1``. All fields must share a shape.
    """
    if not fields:
        raise ValueError("at least one potential-field grid is required")
    stacks: list[np.ndarray] = []
    names: list[str] = []
    shape: tuple[int, int] | None = None
    for raw_name, grid in fields:
        array = np.asarray(grid)
        if array.ndim != 2:
            raise ValueError(f"{raw_name} must be 2D, got shape {array.shape}")
        if shape is None:
            shape = array.shape
        elif array.shape != shape:
            raise ValueError(f"{raw_name} shape {array.shape} != {shape}")
        prefix = str(raw_name).strip()
        if prefix and not prefix.endswith("_"):
            prefix = prefix + "_"
        part = potential_field_ridge_stack(
            array,
            sigmas=sigmas,
            pixel_size=pixel_size,
            tdr_sigma=tdr_sigma,
        )
        stacks.append(part)
        names.extend(channel_names(sigmas, prefix=prefix))
    return np.concatenate(stacks, axis=0), tuple(names)
