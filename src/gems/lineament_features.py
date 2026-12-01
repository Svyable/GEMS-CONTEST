"""Multi-scale geophysical lineament features (NumPy + SciPy only).

Two classical structural responses, computed so they can be concatenated onto
a GEMS feature stack or written to ``.npy`` / GeoTIFF without ever reading
labels:

* A 2D Frangi-style Hessian ridge/scarp filter. At each scale the Hessian
  eigenvalues are ordered ``|λ1| <= |λ2|``. Bright scarps (``λ2 < 0``) and
  dark fault valleys (``λ2 > 0``) each get a vesselness in ``[0, 1]``, and
  the dominant ridge direction is stored as ``(sin 2θ, cos 2θ)`` so the
  angle is continuous modulo π.
* A 2D structure tensor. Coherence / anisotropy
  ``((λ1 - λ2) / (λ1 + λ2 + ε))²`` is high where gradients share one
  direction, and ``log1p(λ1 + λ2)`` is the local gradient energy.

Non-finite input pixels are the valid-mask. They are median-filled before
Gaussian derivatives (a no-op on fully finite arrays) and the outputs are
written back to 0 outside that mask. Outputs are finite ``float32``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.ndimage import gaussian_filter

# Per input band, ``extract_lineament_stack`` emits these maps in order.
HESSIAN_CHANNEL_KEYS: tuple[str, ...] = (
    "ridge_pos",
    "ridge_neg",
    "ridge_max",
    "sin2theta",
    "cos2theta",
)
STRUCTURE_CHANNEL_KEYS: tuple[str, ...] = ("coherence", "gradient_energy")
LINEAMENT_CHANNEL_KEYS: tuple[str, ...] = HESSIAN_CHANNEL_KEYS + STRUCTURE_CHANNEL_KEYS

_EIG_EPS = 1e-12
_COHERENCE_EPS = 1e-8


def compute_hessian_lineament(
    arr: np.ndarray,
    sigmas: Sequence[float] = (2.0, 5.0, 12.0),
    beta: float = 0.5,
    c_quantile: float = 0.95,
) -> dict[str, np.ndarray]:
    """Multi-scale 2D Hessian ridge/scarp vesselness and ridge orientation.

    Parameters
    ----------
    arr:
        2D scalar field. Non-finite samples are excluded from the valid mask.
    sigmas:
        Gaussian scales in pixels. The Hessian at scale ``σ`` is
        ``σ² ∂²(G_σ * I)``, and vesselness is the max over scales.
    beta:
        Frangi blob-suppression scale. The ridge term is
        ``exp(-R_b² / (2 β²))`` with ``R_b = |λ1| / |λ2|``.
    c_quantile:
        Quantile of the Hessian Frobenius norm ``S = sqrt(λ1² + λ2²)`` used
        as Frangi's structureness threshold ``c`` at that scale. A high
        quantile keeps faint background noise from saturating vesselness.

    Returns
    -------
    dict
        ``ridge_pos`` (bright ridge, ``λ2 < 0``), ``ridge_neg`` (dark valley,
        ``λ2 > 0``), ``ridge_max`` (max of the two), and the dominant ridge
        direction ``sin2theta``, ``cos2theta``. Each map is ``float32``,
        zero outside the valid mask, and finite.
    """
    filled, valid = _finite_filled(arr)
    scales = _positive_sigmas(sigmas)
    if not np.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be finite and positive")
    if not np.isfinite(c_quantile) or not 0.0 < c_quantile <= 1.0:
        raise ValueError("c_quantile must be in (0, 1]")

    shape = filled.shape
    ridge_pos = np.zeros(shape, dtype=np.float64)
    ridge_neg = np.zeros(shape, dtype=np.float64)
    best = np.full(shape, -np.inf, dtype=np.float64)
    sin2 = np.zeros(shape, dtype=np.float64)
    cos2 = np.zeros(shape, dtype=np.float64)

    if valid.any():
        for sigma in scales:
            bright, dark, sin_s, cos_s = _hessian_response(
                filled,
                valid,
                sigma=sigma,
                beta=float(beta),
                c_quantile=float(c_quantile),
            )
            ridge_pos = np.maximum(ridge_pos, bright)
            ridge_neg = np.maximum(ridge_neg, dark)
            strength = np.maximum(bright, dark)
            take = strength >= best
            best = np.maximum(best, strength)
            sin2 = np.where(take, sin_s, sin2)
            cos2 = np.where(take, cos_s, cos2)

    ridge_max = np.maximum(ridge_pos, ridge_neg)
    return {
        "ridge_pos": _finalize(ridge_pos, valid),
        "ridge_neg": _finalize(ridge_neg, valid),
        "ridge_max": _finalize(ridge_max, valid),
        "sin2theta": _finalize(sin2, valid),
        "cos2theta": _finalize(cos2, valid),
    }


def compute_structure_tensor_coherence(
    arr: np.ndarray,
    grad_sigma: float = 1.5,
    window_sigma: float = 5.0,
) -> dict[str, np.ndarray]:
    """NaN-safe 2D structure-tensor coherence and gradient energy.

    Gaussian derivatives at ``grad_sigma`` form the outer product, which is
    then integrated with a Gaussian of ``window_sigma``:

        J = [[Jxx, Jxy], [Jxy, Jyy]]

    ``λ1 >= λ2 >= 0`` are the eigenvalues of ``J``. Coherence
    ``((λ1 - λ2) / (λ1 + λ2 + ε))²`` lies in ``[0, 1]`` (0 isotropic, 1 a
    single dominant direction). Gradient energy is ``log1p(λ1 + λ2)``.

    Returns
    -------
    dict
        ``coherence`` and ``gradient_energy``, ``float32``, finite, and 0
        outside the valid mask.
    """
    filled, valid = _finite_filled(arr)
    if not np.isfinite(grad_sigma) or grad_sigma <= 0:
        raise ValueError("grad_sigma must be finite and positive")
    if not np.isfinite(window_sigma) or window_sigma <= 0:
        raise ValueError("window_sigma must be finite and positive")

    if not valid.any():
        zeros = _finalize(np.zeros(filled.shape, dtype=np.float64), valid)
        return {"coherence": zeros, "gradient_energy": zeros.copy()}

    gx = _gaussian_derivative(filled, grad_sigma, (0, 1))
    gy = _gaussian_derivative(filled, grad_sigma, (1, 0))
    jxx = gaussian_filter(gx * gx, sigma=float(window_sigma), mode="reflect")
    jyy = gaussian_filter(gy * gy, sigma=float(window_sigma), mode="reflect")
    jxy = gaussian_filter(gx * gy, sigma=float(window_sigma), mode="reflect")

    trace = jxx + jyy
    det = jxx * jyy - jxy * jxy
    disc = np.sqrt(np.maximum(trace * trace - 4.0 * det, 0.0))
    lambda1 = np.maximum(0.5 * (trace + disc), 0.0)
    lambda2 = np.maximum(0.5 * (trace - disc), 0.0)
    coherence = ((lambda1 - lambda2) / (lambda1 + lambda2 + _COHERENCE_EPS)) ** 2
    energy = np.log1p(lambda1 + lambda2)
    return {
        "coherence": _finalize(np.clip(coherence, 0.0, 1.0), valid),
        "gradient_energy": _finalize(energy, valid),
    }


def extract_lineament_stack(
    feature_stack: np.ndarray,
    channel_indices: Sequence[int] | None = None,
    sigmas: Sequence[float] = (2.0, 5.0, 12.0),
) -> np.ndarray:
    """Stack Hessian and structure-tensor maps for selected bands.

    Parameters
    ----------
    feature_stack:
        ``(C, H, W)`` float raster. A single ``(H, W)`` band is accepted and
        treated as ``C = 1``.
    channel_indices:
        Zero-based bands to transform. ``None`` uses every band.
    sigmas:
        Hessian scales forwarded to :func:`compute_hessian_lineament`.

    Returns
    -------
    np.ndarray
        ``float32`` array of shape ``(len(indices) * 7, H, W)``. Each input
        band contributes, in order: ``ridge_pos``, ``ridge_neg``,
        ``ridge_max``, ``sin2theta``, ``cos2theta``, ``coherence``,
        ``gradient_energy``.
    """
    stack = np.asarray(feature_stack)
    if stack.ndim == 2:
        stack = stack[None, ...]
    if stack.ndim != 3:
        raise ValueError(f"feature_stack must be (C, H, W), got shape {stack.shape}")
    n_bands = int(stack.shape[0])
    indices = _channel_indices(channel_indices, n_bands)
    scales = _positive_sigmas(sigmas)

    planes: list[np.ndarray] = []
    for index in indices:
        band = stack[index]
        hessian = compute_hessian_lineament(band, sigmas=scales)
        structure = compute_structure_tensor_coherence(band)
        for key in HESSIAN_CHANNEL_KEYS:
            planes.append(hessian[key])
        for key in STRUCTURE_CHANNEL_KEYS:
            planes.append(structure[key])
    return np.stack(planes, axis=0).astype(np.float32, copy=False)


def _finite_filled(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(median-filled float64 image, finite mask)``.

    Median fill is a no-op when every sample is finite, so Gaussian
    derivatives on a clean grid match the unmasked filter exactly. Non-finite
    samples are the valid mask and are replaced by the median of the finite
    samples (or 0 when the grid is entirely non-finite).
    """
    values = np.asarray(arr, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"expected a 2D array, got shape {values.shape}")
    valid = np.isfinite(values)
    if valid.all():
        return values, valid
    filled = values.copy()
    if valid.any():
        filled[~valid] = float(np.median(values[valid]))
    else:
        filled[~valid] = 0.0
    return filled, valid


def _positive_sigmas(sigmas: Sequence[float]) -> tuple[float, ...]:
    scales = tuple(float(sigma) for sigma in sigmas)
    if not scales:
        raise ValueError("sigmas must be non-empty")
    if any((not np.isfinite(sigma)) or sigma <= 0 for sigma in scales):
        raise ValueError("sigmas must be finite and positive")
    return scales


def _channel_indices(channel_indices: Sequence[int] | None, n_bands: int) -> tuple[int, ...]:
    if channel_indices is None:
        return tuple(range(n_bands))
    indices = tuple(int(index) for index in channel_indices)
    if not indices:
        raise ValueError("channel_indices must be non-empty when given")
    for index in indices:
        if index < 0 or index >= n_bands:
            raise ValueError(f"channel index {index} is outside [0, {n_bands})")
    return indices


def _hessian_response(
    filled: np.ndarray,
    valid: np.ndarray,
    *,
    sigma: float,
    beta: float,
    c_quantile: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Frangi vesselness and ``(sin 2θ, cos 2θ)`` at one scale."""
    scale = sigma * sigma
    smooth = gaussian_filter(filled, sigma=sigma, mode="reflect")
    hxx = scale * _gaussian_derivative(filled, sigma, (0, 2), smooth=smooth)
    hyy = scale * _gaussian_derivative(filled, sigma, (2, 0), smooth=smooth)
    hxy = scale * _gaussian_derivative(filled, sigma, (1, 1), smooth=smooth)
    lambda1, lambda2, sin2, cos2 = _ridge_eigs_and_orientation(hxx, hxy, hyy)

    structureness = np.sqrt(lambda1 * lambda1 + lambda2 * lambda2)
    if valid.any():
        c_value = float(np.quantile(structureness[valid], c_quantile))
    else:
        c_value = 0.0
    vessel = _frangi_vesselness(lambda1, lambda2, beta=beta, c_value=c_value)
    bright = np.where(lambda2 < 0.0, vessel, 0.0)
    dark = np.where(lambda2 > 0.0, vessel, 0.0)
    if not valid.all():
        bright = np.where(valid, bright, 0.0)
        dark = np.where(valid, dark, 0.0)
        sin2 = np.where(valid, sin2, 0.0)
        cos2 = np.where(valid, cos2, 0.0)
    return bright, dark, sin2, cos2


def _gaussian_derivative(
    image: np.ndarray,
    sigma: float,
    order: tuple[int, int],
    smooth: np.ndarray | None = None,
) -> np.ndarray:
    """Gaussian derivative whose kernel sums to zero.

    SciPy truncates the Gaussian, so a raw second derivative of a constant is
    a tiny nonzero constant. That bias is ``(kernel sum) * G_σ * I``. Removing
    it keeps flat geophysical background from looking like a weak ridge, and
    it does not change the response of a true derivative (first derivatives
    already sum to zero).
    """
    raw = gaussian_filter(image, sigma=float(sigma), order=order, mode="reflect")
    if order == (0, 0):
        return raw
    bias = float(
        gaussian_filter(
            np.ones((1, 1), dtype=np.float64),
            sigma=float(sigma),
            order=order,
            mode="reflect",
        )[0, 0]
    )
    if bias == 0.0:
        return raw
    if smooth is None:
        smooth = gaussian_filter(image, sigma=float(sigma), mode="reflect")
    return raw - bias * smooth


def _ridge_eigs_and_orientation(
    hxx: np.ndarray,
    hxy: np.ndarray,
    hyy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``|λ1| <= |λ2|`` and the along-ridge double-angle vector.

    ``φ = ½ atan2(2 Hxy, Hxx - Hyy)`` is the direction of the algebraically
    larger eigenvector. The ridge runs along the smaller-magnitude
    eigenvector, which is ``φ`` or ``φ + π/2``. Adding ``π/2`` flips
    ``(sin 2φ, cos 2φ)``, so the stored orientation is continuous modulo π
    (a line and the same line reversed are identical).
    """
    diff = hxx - hyy
    disc = np.sqrt(diff * diff + 4.0 * hxy * hxy)
    half_trace = 0.5 * (hxx + hyy)
    lambda_plus = half_trace + 0.5 * disc
    lambda_minus = half_trace - 0.5 * disc
    plus_is_larger = np.abs(lambda_plus) >= np.abs(lambda_minus)
    lambda2 = np.where(plus_is_larger, lambda_plus, lambda_minus)
    lambda1 = np.where(plus_is_larger, lambda_minus, lambda_plus)

    two_phi = np.arctan2(2.0 * hxy, diff)
    sin_along = np.sin(two_phi)
    cos_along = np.cos(two_phi)
    # Larger-magnitude eigenvalue is the across-ridge curvature. When that
    # eigenvalue is the algebraic larger one, the ridge is perpendicular to φ.
    sin2 = np.where(plus_is_larger, -sin_along, sin_along)
    cos2 = np.where(plus_is_larger, -cos_along, cos_along)
    return lambda1, lambda2, sin2, cos2


def _frangi_vesselness(
    lambda1: np.ndarray,
    lambda2: np.ndarray,
    *,
    beta: float,
    c_value: float,
) -> np.ndarray:
    """Frangi vesselness without the bright/dark sign gate."""
    rb2 = (lambda1 * lambda1) / (lambda2 * lambda2 + _EIG_EPS)
    s2 = lambda1 * lambda1 + lambda2 * lambda2
    blob = np.exp(-rb2 / (2.0 * beta * beta))
    if c_value <= _EIG_EPS:
        struct = np.zeros(s2.shape, dtype=np.float64)
    else:
        struct = 1.0 - np.exp(-s2 / (2.0 * c_value * c_value))
    return np.clip(blob * struct, 0.0, 1.0)


def _finalize(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Cast to finite float32 and zero every non-valid pixel."""
    out = np.array(values, dtype=np.float32, copy=True)
    if not valid.all():
        np.copyto(out, 0.0, where=~valid)
    np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return out
