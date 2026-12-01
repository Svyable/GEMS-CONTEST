# Test-Time Augmentation (TTA) Implementation

## Overview

This document describes the optional 8-way dihedral Test-Time Augmentation implementation added to the GEMS-CONTEST repository.

## Files Added

### `src/gems/tta.py`
Core TTA module implementing dihedral group D4 transformations:
- `apply_dihedral(tensor, k)`: Apply transformation k ∈ {0..7}
- `invert_dihedral(tensor, k)`: Invert transformation k
- `predict_with_tta(model, x, mode)`: Run inference with optional TTA

### `tests/test_tta.py`
Comprehensive test suite with 43 tests covering:
- Exact round-trip verification for all transformations
- Equivariance properties
- Integration with U-Net-like models
- Batch processing and various input sizes

## Files Modified

### `scripts/train_full_map.py`
Minimal integration of TTA into inference:
- Import `predict_with_tta` from `gems.tta`
- Add `--tta` CLI argument
- Read `inference.tta` or `tta` from config (default: `"none"`)
- Use `predict_with_tta()` in `infer_windows()` function
- Save TTA mode to metrics JSON

### `scripts/final_sprint.sh`
Optional TTA environment variable forwarding:
- If `TTA` env var is set, pass `--tta $TTA` to `train_full_map.py`
- Preserves default behavior when unset

## Usage

### Via YAML Config
```yaml
inference:
  tta: d4  # or "flips", "8way", "none"
```

### Via CLI
```bash
python scripts/train_full_map.py \
  --features data/raw/gems-geodawn-numerical-features.tif \
  --labels data/raw/existing_faults.tif \
  --template data/raw/example_submission.tif \
  --config configs/reference_unet.yaml \
  --output outputs/prediction.tif \
  --tta d4
```

### Via Environment Variable (final_sprint.sh)
```bash
TTA=d4 bash scripts/final_sprint.sh configs/resnet18_fold0.yaml r18e20
```

## TTA Modes

- `none` (default): Single forward pass, exact current behavior
- `flips`: 4-way TTA over identity, hflip, vflip, hvflip
- `d4` or `8way`: Full 8-way dihedral TTA (all rotations and flips)

## Technical Details

### Dihedral Group D4
The 8 transformations are:
- k=0: identity
- k=1: rotate 90° CCW
- k=2: rotate 180°
- k=3: rotate 270° CCW (90° CW)
- k=4: horizontal flip
- k=5: horizontal flip + rotate 90° CCW
- k=6: horizontal flip + rotate 180° (vertical flip)
- k=7: horizontal flip + rotate 270° CCW

### Inference Pipeline
For TTA inference:
1. Apply transformation k to input tensor
2. Run forward pass through model
3. Apply sigmoid to logits
4. Invert transformation k on predictions
5. Average all transformed predictions

### Backward Compatibility
- Default `tta: none` preserves exact current behavior
- No config files modified
- No data files modified
- All existing tests pass

## Verification

```bash
# Run TTA tests
uv run pytest tests/test_tta.py -v

# Run all core tests
uv run pytest tests/test_tta.py tests/test_prediction.py tests/test_training_ml.py -v
```

All 49 tests pass (43 TTA tests + 6 core training/prediction tests).

## Performance Considerations

TTA modes increase inference time:
- `none`: 1× (baseline)
- `flips`: ~4× 
- `d4`/`8way`: ~8×

The tradeoff is improved prediction quality through averaging over multiple augmentations, which can reduce model variance and improve segmentation consistency.

## Future Enhancements

Potential improvements not included in this initial implementation:
- Multi-scale TTA
- Learned TTA weights
- TTA-specific threshold calibration
- Per-augmentation confidence weighting
