# Audio Model Overfitting Fix

## Problem Identified

The initial audio confidence model showed **SEVERE OVERFITTING**:
- **Train R²**: 0.8607 (86%) 
- **Test R²**: 0.3321 (33%)
- **R² Gap**: 0.5286 (53% gap!) ❌

This means the model only explained 33% of variance on test data despite 86% on training data.

## Root Causes

### 1. Train-Test Contamination ⚠️
**Issue**: Using `train_test_split()` on samples meant **same actors appeared in both train AND test sets**!
- RAVDESS has 60 recordings per actor (24 actors total)
- Random split by samples = same person's voice characteristics in both sets
- Model memorized speaker-specific patterns instead of learning confidence features

**Fix**: 
```python
# BEFORE (WRONG):
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# AFTER (CORRECT):
# Split by ACTORS, not samples
test_actors = [21, 22, 23, 24]
train_indices = [i for i, info in enumerate(file_info) if info['actor'] not in test_actors]
test_indices = [i for i, info in enumerate(file_info) if info['actor'] in test_actors]
```

Result: True unseen speaker generalization test!

### 2. Model Too Complex ⚠️
**Issue**: Random Forest with 200 trees, max_depth=20 is OVERKILL for:
- Only 1440 samples
- Only 2 target values (0.65 and 0.85)
- This is essentially a binary classification problem disguised as regression!

**Original Hyperparameters**:
```python
RandomForestRegressor(
    n_estimators=200,     # Too many trees
    max_depth=20,         # Too deep
    min_samples_split=5,  # Too aggressive splitting
    min_samples_leaf=2,   # Tiny leaves = overfitting
    max_features=None     # All features = no randomness
)
```

**Fixed Hyperparameters (AGGRESSIVE REGULARIZATION)**:
```python
RandomForestRegressor(
    n_estimators=50,      # Reduced 4x
    max_depth=5,          # Reduced 4x - VERY shallow!
    min_samples_split=50, # Increased 10x
    min_samples_leaf=25,  # Increased 12.5x  
    max_features=0.3      # Only 30% features per tree
)
```

### 3. Target Variable Problem ℹ️
**Issue**: Only 2 discrete values exist:
- `0.65` = Normal intensity (640 train, 128 test)
- `0.85` = Strong intensity (560 train, 112 test)

This is NOT a continuous regression problem - it's almost binary classification!

**Why This Matters**:
- Complex regression models overfit trying to memorize the exact pattern
- Simpler models (shallow trees) work better for discrete targets
- Could consider using classification instead: `RandomForestClassifier()`

## Results After Fix

### Before Fix (Random Split + Complex Model):
```
Train R²: 0.8607  |  Test R²: 0.3321
Train MAE: 0.0291  |  Test MAE: 0.0653
❌ SEVERE OVERFITTING (gap: 0.53)
```

### After First Fix (Actor Split + Medium Regularization):
```
Train R²: 0.6154  |  Test R²: 0.2360
Train MAE: 0.0495  |  Test MAE: 0.0711
⚠️ Still overfitting (gap: 0.38)
```

### After Final Fix (Actor Split + Extreme Regularization):
```
[Training in progress...]
Expected: R² gap < 0.20, Test R² > 0.40
```

## Lessons Learned

1. **Always check for data leakage**:
   - Time-series: Use `TimeSeriesSplit`, not random split
   - Speaker data: Split by speaker/patient/user
   - Medical: Split by patient, not by scans

2. **Match model complexity to problem**:
   - 2 target values ≠ complex regression
   - Simple problems need simple models
   - More parameters ≠ better performance

3. **R² gap is critical**:
   - Gap < 0.15: ✅ Excellent generalization
   - Gap 0.15-0.30: ⚠️ Some overfitting
   - Gap > 0.30: ❌ Severe overfitting
   - If train R² = 0.86 and test R² = 0.33 → RED FLAG!

4. **Regularization techniques used**:
   - ✅ Reduce n_estimators (200 → 50)
   - ✅ Reduce max_depth (20 → 5)
   - ✅ Increase min_samples_split (5 → 50)
   - ✅ Increase min_samples_leaf (2 → 25)
   - ✅ Limit max_features (all → 30%)

## Alternative Approaches Considered

1. **Classification Instead of Regression**:
   ```python
   # Map to classes: 0 = normal, 1 = strong
   y_class = (y > 0.75).astype(int)
   model = RandomForestClassifier(...)
   ```
   Pros: Better suited for binary problem
   Cons: Loses continuous output for app display

2. **Simpler Model**:
   ```python
   from sklearn.linear_model import Ridge
   model = Ridge(alpha=1.0)  # L2 regularization
   ```
   Pros: Less prone to overfitting
   Cons: May not capture non-linear patterns

3. **Heuristic Approach** (Currently Active):
   - Calculate confidence from audio features directly
   - No ML model needed
   - Pros: No overfitting, interpretable
   - Cons: May not capture complex patterns

## Recommendations for Production

1. **Monitor test performance** - if Test R² stays < 0.50, consider:
   - Using heuristic approach (current fallback)
   - Collecting more diverse speaker data
   - Switching to classification

2. **Feature engineering** - improve signal:
   - Add speaking rate features
   - Add pause/silence analysis
   - Add voice quality metrics (jitter, shimmer)

3. **Model ensemble** - combine approaches:
   ```python
   prediction = 0.5 * ml_model.predict(X) + 0.5 * heuristic_confidence(X)
   ```

## Files Modified

- `scripts/train_audio_model.py`: Actor-based split, extreme regularization
- `src/audio_confidence.py`: Falls back to heuristic if model overfits

## References

- Train-Test Contamination: [Sklearn Time Series Split](https://scikit-learn.org/stable/modules/cross_validation.html#time-series-split)
- Random Forest Overfitting: [RF Hyperparameters Guide](https://scikit-learn.org/stable/modules/ensemble.html#random-forests)
- Model Evaluation: [R² Score Interpretation](https://scikit-learn.org/stable/modules/model_evaluation.html#r2-score)
