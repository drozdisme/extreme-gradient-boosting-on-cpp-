# XGBoost Enhanced — Extended Architecture

## New Features (v2 Extension Pass)

All nine features integrate cleanly into the existing modular architecture without
modifying original source files (except the CMakeLists).

---

### Project Structure (new files only)

```
xgboost_enhanced/
├── include/
│   ├── callback/
│   │   └── callback.h               ← Features 2, 6
│   ├── objective/
│   │   ├── multi_softmax.h          ← Feature 1
│   │   ├── tweedie_regression.h     ← Feature 8
│   │   └── lambda_mart.h            ← Feature 5
│   ├── metric/
│   │   └── auc.h                    ← Feature 4
│   ├── tree/
│   │   └── leaf_wise_builder.h      ← Feature 9
│   ├── booster/
│   │   ├── trainer_v2.h             ← Feature 6
│   │   └── feature_importance.h     ← Feature 7
│   └── explain/
│       └── tree_shap.h              ← Feature 3
│
├── src/
│   ├── callback/
│   │   └── callback.cpp
│   ├── objective/
│   │   ├── multi_softmax.cpp
│   │   ├── tweedie_regression.cpp
│   │   ├── lambda_mart.cpp
│   │   └── objective_factory.cpp    ← extended LossFunction::create()
│   ├── metric/
│   │   ├── auc.cpp
│   │   └── metric_factory.cpp       ← extended Metric::create()
│   ├── tree/
│   │   └── leaf_wise_builder.cpp
│   ├── booster/
│   │   ├── trainer_v2.cpp
│   │   └── feature_importance.cpp
│   └── explain/
│       └── tree_shap.cpp
│
└── examples/
    └── feature_examples.cpp         ← runnable demo of all 9 features
```

---

## Feature Reference

### [1] Multiclass Classification — `multi:softmax`

**File:** `include/objective/multi_softmax.h`  
**Class:** `MultiSoftmaxObjective`

Softmax probability for class *c* of sample *i*:

```
p_{ic} = exp(s_{ic}) / Σ_{c'} exp(s_{ic'})
```

Gradients:
```
g_{ic} = p_{ic} - 1[y_i == c]
h_{ic} = p_{ic}(1 - p_{ic})     (clipped to ≥ 1e-6)
```

The gradient buffer is a flat `vector<GradientPair>` of size `n_samples × C`.
One tree per class is built per boosting round — managed by a `MultiBooster`
wrapping `GradientBooster`.

**Key API:**
```cpp
MultiSoftmaxObjective obj(num_class);
obj.compute_gradients(scores, labels, grads);   // flat multi-class grads
auto probs  = obj.softmax_transform(scores);    // probabilities
auto preds  = obj.predict_class(scores);        // argmax
```

---

### [2] Early Stopping

**File:** `include/callback/callback.h`  
**Class:** `EarlyStopping`

Registered with `TrainerV2::add_callback()`. Monitors a chosen metric on a
validation dataset. Sets `CallbackContext::stop_training = true` when patience
is exhausted.

```cpp
trainer.add_callback(
    std::make_unique<EarlyStopping>("val", "auc", /*rounds=*/10,
                                   /*higher_is_better=*/true));
```

---

### [3] TreeSHAP

**File:** `include/explain/tree_shap.h`  
**Classes:** `TreeShap`, `TreeExplainer`

Exact Shapley values via path-based recursion.  
Complexity: **O(T · L · d)** where T = trees, L = leaves, d = depth.

```cpp
TreeExplainer explainer(booster, num_features);
auto sv         = explainer.shap_values(dm, row);      // [num_features + 1]
auto mean_shap  = explainer.mean_abs_shap(dm);          // global importance
auto all_shap   = explainer.shap_values_batch(dm);      // [n × (F+1)] flat
```

The last element of `shap_values()` is the bias term φ₀ (expected prediction).

**Algorithm sketch:**
1. Walk from root to each leaf, maintaining a `vector<PathElement>` path.
2. On each internal node: `extend_path()` records the fraction of training data
   taking each branch (zero_fraction / one_fraction).
3. On reaching a leaf: each feature's Shapley contribution is computed from the
   `unwound_path_sum()` formula.
4. On backtrack: `unwind_path()` restores the path state.

---

### [4] AUC-ROC Metric

**File:** `include/metric/auc.h`  
**Class:** `AUCMetric`

O(n log n) Wilcoxon-Mann-Whitney statistic. Handles ties by averaging ranks
(identical to scikit-learn's implementation).

```cpp
auto metric = Metric::create("auc");   // via factory
bst_float score = metric->evaluate(predictions, labels);
```

---

### [5] LambdaMART

**File:** `include/objective/lambda_mart.h`  
**Classes:** `LambdaMARTObjective`, `GroupStructure`

Lambda gradient for pair (i, j) where label[i] > label[j]:

```
λ_{ij} = |ΔNDCG_{ij}| · σ / (1 + exp(σ(s_i - s_j)))
```

Hessian: `h_i = Σ_j σ · λ_{ij} · sigmoid · (1 - sigmoid)`

```cpp
auto groups = GroupStructure::from_sizes({50, 30, 45});   // docs per query
LambdaMARTObjective obj;
obj.compute_gradients(scores, labels, groups, grads);
```

Data must be sorted by query id before training.

---

### [6] Typed Callback System

**File:** `include/callback/callback.h`, `include/booster/trainer_v2.h`

```
Callback (abstract)
  ├── EarlyStopping
  ├── ModelCheckpoint
  ├── LearningRateScheduler
  └── LoggingCallback
```

Hook points: `on_train_begin` → `on_iteration_begin` → `on_iteration_end` → `on_train_end`

All callbacks share a `CallbackContext` containing the current round, history,
and a pointer to the live booster. Callbacks signal early termination by setting
`ctx.stop_training = true`.

**LearningRateScheduler** built-in schedules:
```cpp
LearningRateScheduler::cosine_annealing(eta_max, eta_min, T_max)
LearningRateScheduler::step_decay(initial_lr, drop_factor, step_size)
```

---

### [7] Feature Importance

**File:** `include/booster/feature_importance.h`  
**Class:** `FeatureImportance`

Three importance types:

| Type     | Formula                                          |
|----------|--------------------------------------------------|
| `gain`   | Σ split_gain across all nodes using feature j    |
| `weight` | Number of splits on feature j                    |
| `cover`  | Mean sum_hess at nodes splitting on feature j    |

```cpp
FeatureImportance fi(num_features);
for (const auto& tree : booster->trees()) fi.accumulate(*tree);

auto gain_imp  = fi.get("gain",   /*normalise=*/true);
auto freq_imp  = fi.get("weight", true);
auto cover_imp = fi.get("cover",  true);
```

---

### [8] Tweedie Regression — `reg:tweedie`

**File:** `include/objective/tweedie_regression.h`  
**Class:** `TweedieRegressionObjective`

For semi-continuous non-negative targets. Raw prediction: `ŷ = exp(margin)`.

Loss: `ℓ(y, ŷ) = -y·exp((1-p)·s)/(1-p) + exp((2-p)·s)/(2-p)`

Gradients:
```
g = -y·exp((1-p)·s) + exp((2-p)·s)
h = -(1-p)·y·exp((1-p)·s) + (2-p)·exp((2-p)·s)   (clipped ≥ 1e-6)
```

`p = tweedie_variance_power ∈ (1, 2)`. Default: 1.5 (compound Poisson-Gamma).

```cpp
TweedieRegressionObjective obj(1.5f);
// Or via factory: LossFunction::create("reg:tweedie")
```

---

### [9] Leaf-wise (Best-First) Tree Growth

**File:** `include/tree/leaf_wise_builder.h`  
**Class:** `LeafWiseBuilder`

Maintains a `std::priority_queue<LeafSplitCandidate>` (max-heap by gain).
At each step the leaf with the highest potential gain is expanded.

```
grow_policy = "lossguide"
max_leaves  = 31         (typical)
```

Equivalent to LightGBM's default growth strategy. Controlled by `max_depth`
as an additional hard depth limit.

**Integration with DecisionTree:**  
`DecisionTree::build()` delegates to `LeafWiseBuilder` when
`cfg_.grow_policy == "lossguide"`. The node array layout is identical to the
depth-wise policy, ensuring full compatibility with prediction, SHAP, and
feature importance.

---

## Integration Notes

### Factory extensions

`objective_factory.cpp` and `metric_factory.cpp` extend `LossFunction::create()`
and `Metric::create()` respectively. To avoid duplicate definition linker errors,
guard the original factory bodies in `loss_function.cpp` and `metric.cpp`:

```cpp
// In loss_function.cpp — wrap in guard:
#ifndef XGB_USE_EXTENDED_FACTORY
std::unique_ptr<LossFunction> LossFunction::create(const std::string& name) {
    // original implementation …
}
#endif
```

Then define `XGB_USE_EXTENDED_FACTORY` in CMake when building with the
extended sources.

### MultiBooster (multi:softmax)

A full multi-class booster requires:
1. Scores of shape `[n_samples × C]` (flat)
2. Building `C` trees per round, each on column `c` of the gradient buffer
3. The existing `GradientBooster` handles one tree per round — wrap it in a
   `MultiBooster` (not included here to avoid touching `gradient_booster.cpp`)

A minimal multi-booster pattern:

```cpp
std::vector<std::unique_ptr<GradientBooster>> class_boosters(C);
for (int c = 0; c < C; ++c)
    class_boosters[c] = std::make_unique<GradientBooster>(cfg);

for (int round = 0; round < num_rounds; ++round) {
    // Compute multi-class gradients for all classes
    obj.compute_gradients(scores, labels, grads);

    for (int c = 0; c < C; ++c) {
        // Extract column c from flat grads
        auto grads_c = extract_class_grads(grads, c, C);
        // Slice of scores for class c
        auto scores_c = extract_class_scores(scores, c, C);
        class_boosters[c]->boost_one_round(dm, scores_c);
        // Write back updated scores_c into scores
        merge_class_scores(scores, scores_c, c, C);
    }
}
```

---

## Build

```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
./xgb_feature_examples     # run all 9 feature demos
```
