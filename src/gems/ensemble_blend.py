"""Out-of-fold logit, power, and rank blending for probability maps.

``tversky`` and ``distance_tversky`` trainings do not share a probability
scale. A weighted mean in probability space lets the compressed model drag
thin-fault scores down. Blending in logit space (with a per-model
temperature) or after percentile ranks compares the models on a common
scale. Weights, temperatures, and the decision threshold for fold ``k`` are
fit only on the other folds, then frozen and scored on fold ``k`` with
:func:`gems.metric.distance_weighted_tversky`.

The full-data weights returned alongside the LOFO scores are an in-sample
fit for applying the blend to a label-free test map. They are not an
unbiased estimate; use ``mean_score``, ``std_score``, and
``aggregate_oof_score`` for that.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

from gems.calibration import exact_threshold_curve
from gems.metric import distance_weighted_tversky

BLEND_MODES = ("prob", "logit", "power", "rank")
_DEFAULT_TEMPERATURES = (0.25, 0.5, 0.75, 1.0, 1.5, 2.5)


@dataclass(frozen=True)
class LofoFoldFit:
    """Parameters fit without fold ``fold_index`` and the score on that fold."""

    fold_index: int
    weights: np.ndarray
    temperatures: np.ndarray
    threshold: float
    score: float


@dataclass(frozen=True)
class LofoBlendResult:
    """Leave-one-fold-out blend and the full-data parameters for deployment."""

    mode: str
    power: float
    calibrate_temperature: bool
    folds: tuple[LofoFoldFit, ...]
    mean_score: float
    std_score: float
    aggregate_oof_score: float
    full_data_weights: np.ndarray
    full_data_temperatures: np.ndarray
    full_data_threshold: float
    full_data_score: float

    @property
    def per_fold_scores(self) -> np.ndarray:
        return np.array([fold.score for fold in self.folds], dtype=np.float64)


def apply_blend(
    probs_by_model: np.ndarray | Sequence[np.ndarray],
    weights: np.ndarray | Sequence[float],
    mode: str = "prob",
    temperatures: np.ndarray | Sequence[float] | float | None = None,
    power: float = 1.0,
    eps: float = 1e-6,
) -> np.ndarray:
    """Blend ``M`` probability maps of shape ``(M, H, W)`` into one map.

    Modes
    -----
    prob:
        Weighted mean ``sum w_i p_i``.
    logit:
        ``sigmoid(sum w_i * logit(clip(p_i)) / T_i)``. ``T_i = 1`` when
        ``temperatures`` is omitted. ``T < 1`` sharpens a compressed model.
    power:
        Generalized mean ``(sum w_i p_i^gamma) ^ (1/gamma)``. ``gamma = 0``
        is the weighted geometric mean.
    rank:
        Weighted mean of per-map average-rank percentiles in ``[0, 1]``.
        Strictly increasing recalibrations leave the result unchanged.
    """
    probs = _as_prob_stack(probs_by_model)
    _check_probabilities(probs)
    probs = np.clip(probs, 0.0, 1.0)
    normalized = _normalize_weights(weights, probs.shape[0])
    if mode not in BLEND_MODES:
        raise ValueError(f"mode must be one of {BLEND_MODES}, got {mode!r}")
    if not np.isfinite(power):
        raise ValueError("power must be finite")
    if eps <= 0 or not np.isfinite(eps):
        raise ValueError("eps must be a positive finite number")

    if mode == "prob":
        blended = np.tensordot(normalized, probs, axes=(0, 0))
    elif mode == "logit":
        temps = _as_temperatures(temperatures, probs.shape[0])
        logits = _logit(probs, eps)
        blended = expit(np.tensordot(normalized / temps, logits, axes=(0, 0)))
    elif mode == "power":
        blended = _power_mean(probs, normalized, float(power), eps)
    else:
        ranked = np.stack([_percentile_rank(probs[i]) for i in range(probs.shape[0])])
        blended = np.tensordot(normalized, ranked, axes=(0, 0))
    return np.clip(np.asarray(blended, dtype=np.float64), 0.0, 1.0)


def fit_lofo_blend(
    oof_probs_by_model: np.ndarray | Sequence[np.ndarray],
    y_true: np.ndarray,
    fold_masks: np.ndarray | Sequence[np.ndarray],
    mode: str = "logit",
    calibrate_temperature: bool = True,
    *,
    power: float = 1.0,
    temperature_grid: Sequence[float] = _DEFAULT_TEMPERATURES,
    weight_step: float | None = None,
    alpha: float = 0.2,
    beta: float = 0.8,
    radius_pixels: float = 3.0,
    eps: float = 1e-6,
) -> LofoBlendResult:
    """Fit simplex weights under strict leave-one-fold-out.

    For each fold ``k`` the simplex weights, the optional per-model logit
    temperatures, and the probability threshold are chosen by maximizing
    :func:`gems.metric.distance_weighted_tversky` on the union of the other
    folds. Fold ``k`` labels are not read. The frozen parameters are then
    scored on fold ``k``.

    Temperature search runs only for ``mode="logit"`` when
    ``calibrate_temperature`` is true. Other modes keep ``T_i = 1`` and
    ignore that flag. The search is a deterministic grid (equal weights and
    ``T = 1`` win exact score ties) so a change to fold ``k`` labels cannot
    change fold ``k``'s parameters.
    """
    if mode not in BLEND_MODES:
        raise ValueError(f"mode must be one of {BLEND_MODES}, got {mode!r}")
    probs = _as_prob_stack(oof_probs_by_model)
    _check_probabilities(probs)
    probs = np.clip(probs, 0.0, 1.0)
    labels = _as_labels(y_true, probs.shape[1:])
    masks, fold_ids = _as_fold_masks(fold_masks, probs.shape[1:])
    do_temperature = bool(calibrate_temperature) and mode == "logit"
    step = 0.1 if weight_step is None else float(weight_step)
    if probs.shape[0] > 3 and weight_step is None:
        step = 0.2 if probs.shape[0] <= 5 else 0.5
    metric_kwargs = {
        "alpha": alpha,
        "beta": beta,
        "radius_pixels": radius_pixels,
    }

    fold_fits: list[LofoFoldFit] = []
    heldout_binary = np.zeros(labels.shape, dtype=np.float64)
    union = np.zeros(labels.shape, dtype=bool)
    for index, (fold_id, heldout) in enumerate(zip(fold_ids, masks, strict=True)):
        train = np.zeros(labels.shape, dtype=bool)
        for other_index, other in enumerate(masks):
            if other_index != index:
                train |= other
        weights, temps, threshold, _train_score = _fit_on_mask(
            probs,
            labels,
            train,
            mode=mode,
            temperatures=_temperature_settings(
                probs.shape[0], mode, do_temperature, temperature_grid
            ),
            power=power,
            weight_step=step,
            eps=eps,
            metric_kwargs=metric_kwargs,
        )
        blended = apply_blend(
            probs, weights, mode=mode, temperatures=temps, power=power, eps=eps
        )
        heldout_score = _score_threshold(
            blended, labels, heldout, threshold, metric_kwargs
        )
        heldout_binary[heldout] = blended[heldout] >= threshold
        union |= heldout
        fold_fits.append(
            LofoFoldFit(
                fold_index=int(fold_id),
                weights=weights,
                temperatures=temps,
                threshold=float(threshold),
                score=float(heldout_score),
            )
        )

    scores = np.array([fold.score for fold in fold_fits], dtype=np.float64)
    aggregate = distance_weighted_tversky(
        heldout_binary, labels, valid_mask=union, **metric_kwargs
    )
    full_weights, full_temps, full_threshold, full_score = _fit_on_mask(
        probs,
        labels,
        union,
        mode=mode,
        temperatures=_temperature_settings(
            probs.shape[0], mode, do_temperature, temperature_grid
        ),
        power=power,
        weight_step=step,
        eps=eps,
        metric_kwargs=metric_kwargs,
    )
    return LofoBlendResult(
        mode=mode,
        power=float(power),
        calibrate_temperature=do_temperature,
        folds=tuple(fold_fits),
        mean_score=float(scores.mean()),
        std_score=float(scores.std()),
        aggregate_oof_score=float(aggregate),
        full_data_weights=full_weights,
        full_data_temperatures=full_temps,
        full_data_threshold=float(full_threshold),
        full_data_score=float(full_score),
    )


def _fit_on_mask(
    probs: np.ndarray,
    labels: np.ndarray,
    train_mask: np.ndarray,
    *,
    mode: str,
    temperatures: Sequence[np.ndarray],
    power: float,
    weight_step: float,
    eps: float,
    metric_kwargs: dict[str, float],
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Grid-search weights and temperatures. ``train_mask`` hides held-out labels."""
    if not train_mask.any():
        raise ValueError("training mask is empty")
    n_models = probs.shape[0]
    equal = np.full(n_models, 1.0 / n_models, dtype=np.float64)
    best_key: tuple[float, float, float] | None = None
    best: tuple[np.ndarray, np.ndarray, float, float] | None = None
    for temps in temperatures:
        for weights in _simplex_weights(n_models, weight_step):
            blended = apply_blend(
                probs, weights, mode=mode, temperatures=temps, power=power, eps=eps
            )
            curve = exact_threshold_curve(
                blended, labels, valid_mask=train_mask, **metric_kwargs
            )
            score = float(curve.scores.max())
            # Higher score wins. Exact ties keep the candidate closer to equal
            # weights and to unit temperature, which is visited first.
            key = (
                score,
                -float(np.sum((weights - equal) ** 2)),
                -float(np.sum((temps - 1.0) ** 2)),
            )
            if best_key is None or key > best_key:
                best_key = key
                best = (
                    weights.copy(),
                    temps.copy(),
                    float(curve.best_threshold),
                    score,
                )
    if best is None:
        raise ValueError("no blend candidates to fit")
    return best


def _score_threshold(
    blended: np.ndarray,
    labels: np.ndarray,
    mask: np.ndarray,
    threshold: float,
    metric_kwargs: dict[str, float],
) -> float:
    binary = np.zeros(labels.shape, dtype=np.float64)
    binary[mask] = blended[mask] >= threshold
    return float(
        distance_weighted_tversky(binary, labels, valid_mask=mask, **metric_kwargs)
    )


def _as_prob_stack(probs_by_model: np.ndarray | Sequence[np.ndarray]) -> np.ndarray:
    if isinstance(probs_by_model, np.ndarray):
        probs = np.asarray(probs_by_model, dtype=np.float64)
        if probs.ndim != 3 or probs.shape[0] < 1:
            raise ValueError("probs_by_model must have shape (M, H, W) with M >= 1")
        return probs
    arrays = [np.asarray(prob, dtype=np.float64) for prob in probs_by_model]
    if not arrays or any(prob.ndim != 2 for prob in arrays):
        raise ValueError("probs_by_model must be (M, H, W) or a sequence of (H, W) maps")
    shapes = {prob.shape for prob in arrays}
    if len(shapes) != 1:
        raise ValueError("every probability map must share the same shape")
    return np.stack(arrays, axis=0)


def _check_probabilities(probs: np.ndarray) -> None:
    if not np.isfinite(probs).all():
        raise ValueError("probabilities must be finite")
    if float(probs.min()) < -1e-6 or float(probs.max()) > 1.0 + 1e-6:
        raise ValueError("probabilities must lie in [0, 1]")


def _as_labels(y_true: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    labels = np.asarray(y_true)
    if labels.shape != shape:
        raise ValueError("y_true must match the probability map shape")
    if labels.dtype == bool:
        return labels
    return labels > 0


def _as_fold_masks(
    fold_masks: np.ndarray | Sequence[np.ndarray],
    shape: tuple[int, int],
) -> tuple[tuple[np.ndarray, ...], tuple[int, ...]]:
    if isinstance(fold_masks, np.ndarray) and fold_masks.dtype == bool and fold_masks.ndim == 3:
        masks = tuple(np.asarray(fold_masks[i], dtype=bool) for i in range(fold_masks.shape[0]))
        fold_ids = tuple(range(len(masks)))
    elif (
        isinstance(fold_masks, np.ndarray)
        and fold_masks.ndim == 2
        and fold_masks.dtype != bool
        and np.issubdtype(fold_masks.dtype, np.integer)
    ):
        if fold_masks.shape != shape:
            raise ValueError("integer fold map must match the probability map shape")
        fold_ids = tuple(int(value) for value in np.unique(fold_masks) if int(value) >= 0)
        masks = tuple(fold_masks == fold_id for fold_id in fold_ids)
    elif isinstance(fold_masks, Sequence) and not isinstance(fold_masks, (str, bytes)):
        masks = tuple(np.asarray(mask, dtype=bool) for mask in fold_masks)
        fold_ids = tuple(range(len(masks)))
    else:
        raise ValueError(
            "fold_masks must be a sequence of boolean masks, a (K, H, W) boolean "
            "array, or an integer fold-id map"
        )
    if len(masks) < 2:
        raise ValueError("leave-one-fold-out requires at least two folds")
    coverage = np.zeros(shape, dtype=np.int16)
    for fold_id, mask in zip(fold_ids, masks, strict=True):
        if mask.shape != shape:
            raise ValueError(f"fold {fold_id} mask must match the probability map shape")
        if not mask.any():
            raise ValueError(f"fold {fold_id} mask is empty")
        coverage += mask.astype(np.int16)
    if np.any(coverage > 1):
        raise ValueError("fold masks must be disjoint")
    return masks, fold_ids


def _normalize_weights(weights: np.ndarray | Sequence[float], n_models: int) -> np.ndarray:
    vector = np.asarray(weights, dtype=np.float64).reshape(-1)
    if vector.shape != (n_models,):
        raise ValueError(f"weights must have length {n_models}")
    if not np.isfinite(vector).all() or np.any(vector < 0):
        raise ValueError("weights must be finite and non-negative")
    total = float(vector.sum())
    if total <= 0:
        raise ValueError("weights must sum to a positive value")
    return vector / total


def _as_temperatures(
    temperatures: np.ndarray | Sequence[float] | float | None,
    n_models: int,
) -> np.ndarray:
    if temperatures is None:
        return np.ones(n_models, dtype=np.float64)
    if np.isscalar(temperatures):
        vector = np.full(n_models, float(temperatures), dtype=np.float64)
    else:
        vector = np.asarray(temperatures, dtype=np.float64).reshape(-1)
    if vector.shape != (n_models,):
        raise ValueError(f"temperatures must have length {n_models}")
    if not np.isfinite(vector).all() or np.any(vector <= 0):
        raise ValueError("temperatures must be finite and positive")
    return vector


def _logit(probs: np.ndarray, eps: float) -> np.ndarray:
    clipped = np.clip(probs, eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


def _power_mean(probs: np.ndarray, weights: np.ndarray, gamma: float, eps: float) -> np.ndarray:
    if abs(gamma) < 1e-8:
        return np.exp(np.tensordot(weights, np.log(np.clip(probs, eps, 1.0)), axes=(0, 0)))
    floor = eps if gamma < 0 else 0.0
    mixed = np.tensordot(weights, np.power(np.clip(probs, floor, 1.0), gamma), axes=(0, 0))
    return np.power(np.maximum(mixed, 0.0), 1.0 / gamma)


def _percentile_rank(values: np.ndarray) -> np.ndarray:
    flat = values.reshape(-1)
    if flat.size == 1 or np.all(flat == flat[0]):
        return np.full(values.shape, 0.5, dtype=np.float64)
    ranks = rankdata(flat, method="average")
    return ((ranks - 1.0) / (flat.size - 1.0)).reshape(values.shape)


def _simplex_weights(n_models: int, step: float) -> tuple[np.ndarray, ...]:
    if n_models < 1:
        raise ValueError("at least one model is required")
    if not np.isfinite(step) or step <= 0 or step > 1:
        raise ValueError("weight_step must lie in (0, 1]")
    levels = max(1, round(1.0 / step))
    counts = itertools.product(range(levels + 1), repeat=n_models)
    grid = [
        np.asarray(combo, dtype=np.float64) / levels
        for combo in counts
        if sum(combo) == levels
    ]
    equal = np.full(n_models, 1.0 / n_models, dtype=np.float64)
    vertices = []
    for index in range(n_models):
        vertex = np.zeros(n_models, dtype=np.float64)
        vertex[index] = 1.0
        vertices.append(vertex)
    ordered: list[np.ndarray] = []
    seen: set[tuple[float, ...]] = set()
    for weights in (equal, *vertices, *grid):
        key = tuple(np.round(weights, 8))
        if key not in seen:
            seen.add(key)
            ordered.append(np.asarray(weights, dtype=np.float64))
    ordered.sort(key=lambda weights: (float(np.sum((weights - equal) ** 2)), tuple(weights)))
    return tuple(ordered)


def _temperature_settings(
    n_models: int,
    mode: str,
    calibrate: bool,
    grid: Sequence[float],
) -> tuple[np.ndarray, ...]:
    ones = np.ones(n_models, dtype=np.float64)
    if mode != "logit" or not calibrate:
        return (ones,)
    values = np.asarray(tuple(grid), dtype=np.float64).reshape(-1)
    if values.size == 0 or not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("temperature_grid must contain positive finite values")
    values = np.unique(values)
    if values.size**n_models <= 256:
        settings = [
            np.asarray(combo, dtype=np.float64)
            for combo in itertools.product(values.tolist(), repeat=n_models)
        ]
    else:
        # One model moves at a time so a wide ensemble stays on a small grid.
        settings = [ones.copy()]
        for index in range(n_models):
            for value in values.tolist():
                if value == 1.0:
                    continue
                row = ones.copy()
                row[index] = value
                settings.append(row)
    settings.sort(key=lambda temps: (float(np.sum((temps - 1.0) ** 2)), tuple(temps)))
    return tuple(settings)
