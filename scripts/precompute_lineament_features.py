"""Precompute multi-scale lineament features for a feature raster.

Reads a multi-band ``.npy`` stack ``(C, H, W)`` or a GeoTIFF and writes the
Hessian / structure-tensor stack from ``gems.lineament_features``. The script
never reads a label raster: only the feature grid goes in, and only derived
feature bands come out.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from gems.lineament_features import LINEAMENT_CHANNEL_KEYS, extract_lineament_stack

_NPY = ".npy"
_TIFF = {".tif", ".tiff"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Precompute Frangi-style ridge/scarp and structure-tensor lineament "
            "features from a multi-band feature raster. Does not read labels."
        )
    )
    parser.add_argument("--input", required=True, type=Path, help="Feature raster (.npy or GeoTIFF)")
    parser.add_argument("--output", required=True, type=Path, help="Output .npy or GeoTIFF")
    parser.add_argument(
        "--channels",
        default=None,
        help="Comma-separated zero-based band indices (default: every band)",
    )
    parser.add_argument(
        "--sigmas",
        default="2,5,12",
        help="Comma-separated Hessian scales in pixels (default: 2,5,12)",
    )
    args = parser.parse_args(argv)

    channels = None if args.channels is None else _parse_ints(args.channels, parser, "--channels")
    sigmas = _parse_floats(args.sigmas, parser, "--sigmas")
    stack, profile = read_feature_stack(args.input)
    features = extract_lineament_stack(stack, channel_indices=channels, sigmas=sigmas)
    selected = tuple(range(stack.shape[0])) if channels is None else channels
    write_feature_stack(args.output, features, profile=profile, band_indices=selected)
    print(
        f"wrote {args.output} shape={tuple(features.shape)} dtype={features.dtype} "
        f"from {args.input} bands={selected}"
    )
    return 0


def read_feature_stack(path: Path) -> tuple[np.ndarray, dict | None]:
    """Load a ``(C, H, W)`` feature stack. GeoTIFF nodata becomes NaN."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == _NPY:
        array = np.load(path, allow_pickle=False)
        return _as_chw(array), None
    if suffix in _TIFF:
        try:
            import rasterio
        except ImportError as exc:
            raise SystemExit("rasterio is required to read GeoTIFF features") from exc
        with rasterio.open(path) as src:
            masked = src.read(masked=True)
            array = np.asarray(masked.filled(np.nan), dtype=np.float32)
            profile = src.profile.copy()
        return _as_chw(array), profile
    raise SystemExit(f"unsupported input {path.name!r}; expected .npy, .tif, or .tiff")


def write_feature_stack(
    path: Path,
    features: np.ndarray,
    *,
    profile: dict | None,
    band_indices: tuple[int, ...],
) -> None:
    """Write ``(C, H, W)`` float32 features. No label bands are copied."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    array = np.asarray(features, dtype=np.float32)
    if suffix == _NPY:
        np.save(path, array)
        return
    if suffix not in _TIFF:
        raise SystemExit(f"unsupported output {path.name!r}; expected .npy, .tif, or .tiff")
    try:
        import rasterio
    except ImportError as exc:
        raise SystemExit("rasterio is required to write GeoTIFF features") from exc

    count, height, width = array.shape
    out_profile = dict(profile or {})
    out_profile.update(
        driver="GTiff",
        height=height,
        width=width,
        count=count,
        dtype="float32",
        nodata=None,
    )
    out_profile.pop("photometric", None)
    out_profile.pop("blockysize", None)
    with rasterio.open(path, "w", **out_profile) as dst:
        dst.write(array)
        for band_index, source_index in enumerate(band_indices):
            for key_index, key in enumerate(LINEAMENT_CHANNEL_KEYS):
                dst.set_band_description(
                    band_index * len(LINEAMENT_CHANNEL_KEYS) + key_index + 1,
                    f"band{source_index}:{key}",
                )


def _as_chw(array: np.ndarray) -> np.ndarray:
    values = np.asarray(array)
    if values.ndim == 2:
        values = values[None, ...]
    if values.ndim != 3:
        raise SystemExit(f"feature raster must be (C, H, W) or (H, W), got shape {values.shape}")
    return values


def _parse_floats(text: str, parser: argparse.ArgumentParser, flag: str) -> tuple[float, ...]:
    parts = [part.strip() for part in text.split(",") if part.strip()]
    if not parts:
        parser.error(f"{flag} needs at least one value")
    try:
        return tuple(float(part) for part in parts)
    except ValueError:
        parser.error(f"{flag} must be comma-separated floats, got {text!r}")
        raise AssertionError("parser.error always exits")


def _parse_ints(text: str, parser: argparse.ArgumentParser, flag: str) -> tuple[int, ...]:
    parts = [part.strip() for part in text.split(",") if part.strip()]
    if not parts:
        parser.error(f"{flag} needs at least one index")
    try:
        return tuple(int(part) for part in parts)
    except ValueError:
        parser.error(f"{flag} must be comma-separated integers, got {text!r}")
        raise AssertionError("parser.error always exits")


if __name__ == "__main__":
    raise SystemExit(main())
