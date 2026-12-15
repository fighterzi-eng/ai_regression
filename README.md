# ai_regression


---

## 1. Problem 1: Regression (California House Prices)

### 1.1 Data and split

- Dataset: `data/California_Houses.csv` — 20,640 rows and 13 input features.
- Target: `Median_House_Value` (US dollars).
- The data was split randomly with `random_state=42` into:
  - Training: 14,447 rows (~70%)
  - Validation: 3,097 rows (~15%)
  - Test: 3,096 rows (~15%)

### 1.2 Preprocessing

- `MinMaxScaler` was fit on the training set only and applied to validation and test features.
- The target was also scaled with a separate `MinMaxScaler` for the gradient-based models, and predictions were transformed back to dollars with `to_price` before computing MSE and R².
- For Lasso (L1), features were standardized with `StandardScaler` fit on the training set only. This is important because the L1 penalty is applied to the absolute value of weights and therefore depends on feature scale.

### 1.3 Models and algorithms

1. **Linear Regression** — closed-form ordinary least squares on the scaled features.
2. **Batch Gradient Descent (custom `BatchGD` class)** — full-batch gradient descent with a bias column:
   - Learning rate `0.1`, 3,000 epochs, weights initialized to zero.
   - Update: `w = w - lr * (Xᵀ(Xw - y)) / n`.
3. **Stochastic Gradient Descent** — `SGDRegressor(penalty=None, alpha=0, max_iter=3000, tol=1e-5, random_state=42)`.
4. **Lasso (Linear Regression with L1 Regularization)** — `Lasso` with alpha (regularization strength) tuned on the validation set over `[0.1, 1, 10, 100, 300, 1000]`.

#### Lasso alpha tuning (validation set)

| Alpha | Validation MSE | Validation R² | Zero coefficients |
|---:|---:|---:|---:|
| 0.1 | 4,603,042,805.49 | 0.6559 | 0 / 13 |
| 1 | 4,603,259,352.18 | 0.6559 | 0 / 13 |
| 10 | 4,605,552,979.63 | 0.6557 | 0 / 13 |
| 100 | 4,639,902,906.45 | 0.6532 | 1 / 13 |
| 300 | 4,664,674,353.84 | 0.6513 | 3 / 13 |
| 1000 | 4,763,804,730.81 | 0.6439 | 4 / 13 |

The best validation R² was obtained at `alpha = 0.1`.

### 1.4 Results

| Model | Validation MSE | Test MSE | Validation R² | Test R² |
|:---|---:|---:|---:|---:|
| Linear Regression | 4,603,018,887.77 | 4,857,042,102.16 | 0.6559 | 0.6294 |
| Lasso (L1, alpha = 0.1) | 4,603,042,805.49 | 4,857,052,201.03 | 0.6559 | 0.6294 |
| Batch GD | 5,204,543,232.16 | 5,368,653,980.20 | 0.6110 | 0.5903 |
| SGD | 5,237,294,733.36 | 5,391,053,672.25 | 0.6085 | 0.5886 |

### 1.5 Comments and comparison

- **Linear Regression vs. Lasso:** The tuned Lasso penalty is very small (`alpha = 0.1`), so Lasso and ordinary Linear Regression give almost identical results and no coefficient is removed. Larger penalties make the model sparse — for example, `alpha = 300` zeroes three city-distance coefficients — but slightly reduce validation and test R². For this dataset, strong L1 regularization does not improve predictive performance.
- **Batch GD vs. SGD:** Batch GD achieves a lower test MSE than SGD. Batch GD computes the gradient using the whole training set each epoch, so its updates are less noisy; SGD updates using individual samples and is noisier. Both gradient methods are still below the direct Linear Regression solution at 3,000 epochs. Running Batch GD longer improves its validation R² (toward the Linear Regression solution), confirming that it had not fully converged at 3,000 epochs.
- **Direct solution:** Linear Regression (closed-form least squares) gives the best MSE and R². Lasso matches it closely when the tuned L1 penalty is small.
- **Overfitting/underfitting:** Validation and test scores are close for every model, which indicates no clear overfitting. There is a gap between the linear models and Batch GD/SGD because the gradient models had not fully converged.

### 1.6 Sample inference test

Three test-set rows were passed through each trained model (predictions in dollars):

| Test row index | True house value | Linear Regression | Lasso | Batch GD | SGD |
|---:|---:|---:|---:|---:|---:|
| 20046 | 47,700.0 | 35,129.3 | 35,127.1 | 32,606.0 | 33,012.0 |
| 3024 | 45,800.0 | 174,552.7 | 174,550.6 | 146,575.5 | 146,613.5 |
| 15663 | 500,001.0 | 332,878.1 | 332,870.4 | 259,420.0 | 259,694.5 |

All models produce similar predictions, and Lasso predictions are nearly identical to Linear Regression, as expected from the very small tuned penalty.

---

## 2. Problem 2: Classification & Clustering (GTZAN Music Genres)

### 2.1 Data and split

- Dataset: `data/features_30_sec.csv` — 1,000 clips, 10 genres (100 clips each), 57 numeric audio features.
- `filename` and `length` columns were dropped; `label` is the target.
- Split with `random_state=42`:
  - Training: 699 rows
  - Validation: 151 rows
  - Test: 150 rows

### 2.2 Preprocessing and PCA

- Features were standardized using `StandardScaler` fit on the training set only.
- PCA was fit on the scaled training samples only with `n_components=0.95`, keeping **33 principal components** (95% of explained variance).
- The same scaler and PCA were used to transform validation and test sets. No test/validation data was used during fitting.

### 2.3 Softmax regression

- Model: `LogisticRegression(solver="lbfgs", max_iter=3000)` on the 33 PCA features (multinomial softmax regression).
- Validation: accuracy **0.689**, macro F1 **0.681**.
- Test: accuracy **0.660**, macro precision **0.678**, macro recall **0.689**, macro F1 **0.678** (weighted F1 0.658).

Per-class test results:

| Genre | Precision | Recall | F1 | Support |
|:---|---:|---:|---:|---:|
| blues | 0.429 | 0.333 | 0.375 | 18 |
| classical | 1.000 | 1.000 | 1.000 | 9 |
| country | 0.706 | 0.545 | 0.615 | 22 |
| disco | 0.750 | 0.750 | 0.750 | 12 |
| hiphop | 0.500 | 0.667 | 0.571 | 9 |
| jazz | 0.833 | 0.750 | 0.789 | 20 |
| metal | 0.778 | 0.933 | 0.848 | 15 |
| pop | 0.727 | 0.727 | 0.727 | 11 |
| reggae | 0.625 | 0.556 | 0.588 | 18 |
| rock | 0.435 | 0.625 | 0.513 | 16 |

Confusion matrix (test set):

![Softmax regression test confusion matrix](figures/softmax_confusion_matrix.png)

### 2.4 Clustering-based classification

#### K-Means

- `KMeans(n_clusters=k, n_init=10, random_state=42, max_iter=3000)` was fit on the PCA-reduced training samples without labels.
- Each cluster was labeled with the most frequent training label in that cluster (majority vote).
- Validation/test samples were assigned using the nearest centroid (`km.predict`).
- Tuning on validation:

| k | Validation accuracy | Validation macro F1 |
|---:|---:|---:|
| 10 | 0.344 | 0.261 |
| 20 | 0.417 | 0.395 |
| 30 | 0.470 | 0.496 |
| 50 | 0.556 | 0.546 |
| 70 | 0.576 | 0.583 |
| 100 | 0.589 | 0.595 |

- Selected model: **k = 100**.
- Test: accuracy **0.540**, macro precision **0.570**, macro recall **0.558**, macro F1 **0.544**.

Confusion matrix (test set):

![K-Means test confusion matrix](figures/kmeans_confusion_matrix.png)

#### DBSCAN

- For each `min_samples` in `[2, 3, 5, 10]`, distances from each training point to its `min_samples`-th nearest neighbour were computed.
- Candidate `eps` values were chosen as quantiles `[0.1, 0.2, ..., 0.9]` of these distances (without shrinking them). This lets the candidate radius match the actual spread of the data.
- Each candidate was evaluated on validation using macro F1. Clusters were labeled by the majority training label, ignoring noise (`-1`).
- Validation/test samples were assigned to the cluster of their nearest **core training sample** using `NearestNeighbors`.
- Best settings: **eps = 2.985**, **min_samples = 2**, 42 clusters, 559 of 699 training points marked as noise.
- Validation: macro F1 **0.384**.
- Test: accuracy **0.413**, macro precision **0.427**, macro recall **0.434**, macro F1 **0.393**.

Confusion matrix (test set):

![DBSCAN test confusion matrix](figures/dbscan_confusion_matrix.png)

### 2.5 Comparisons and comments

#### Softmax regression vs. clustering-based classification

| Model | Test accuracy | Test macro precision | Test macro recall | Test macro F1 |
|:---|---:|---:|---:|---:|
| Softmax regression | 0.660 | 0.678 | 0.689 | 0.678 |
| K-Means (k = 100) | 0.540 | 0.570 | 0.558 | 0.544 |
| DBSCAN (eps = 2.985, min_samples = 2) | 0.413 | 0.427 | 0.434 | 0.393 |

- Softmax regression is the strongest model because it is supervised and learns decision boundaries directly from all training labels.
- Clustering is unsupervised: it groups acoustically similar clips first and only then assigns each cluster the majority training label, so cluster boundaries do not necessarily match genre boundaries.
- K-Means reaches 54% test accuracy without using any labels, showing that the audio features contain useful genre structure. However, it still trails softmax by about 12 percentage points.
- Softmax performs especially well on classical (F1 = 1.000) and metal (F1 = 0.848), while blues (0.375) and rock (0.513) are harder due to overlapping audio characteristics.

#### K-Means vs. DBSCAN

- K-Means clearly beats DBSCAN on validation and test (test accuracy 0.540 vs. 0.413; macro F1 0.544 vs. 0.393).
- K-Means validation performance improves steadily as `k` increases up to `k = 100`. Since 100 was the largest k tested, even larger values might improve it further.
- K-Means assigns every sample to a cluster and assumes roughly spherical clusters; it uses all training points. Its main errors are between genres with similar features (for example, rock recall 0.250 and reggae recall 0.278).
- DBSCAN does not require choosing `k` and can find arbitrarily shaped clusters, but it is sensitive to `eps` and `min_samples` and struggles in the 33-dimensional PCA space: 559 of 699 training points are treated as noise, leaving only 140 points in 42 small clusters. Ignoring noise and using nearest-core-sample prediction loses a lot of information, which explains its lower scores.

#### General comments

- Genres with overlapping audio features (blues, rock, country, reggae) cause most of the confusion in all models, while classical and metal are easiest to separate.
- Validation and test scores are reasonably close for all models (softmax 0.689/0.660, K-Means 0.589/0.540, DBSCAN 0.397/0.413), so there is no strong evidence of overfitting.
- The test set has only 150 samples, so per-class precision/recall/F1 values are noisy.
- Note: the current split is random and not stratified by class, so class counts in validation/test are uneven. Adding `stratify=y` and `stratify=y_temp` would fully satisfy the assignment's stratified-split requirement.

### 2.6 Sample inference test

A few test-set audio files were passed through the scaler, PCA, and each trained classifier:

| Test file | True genre | Softmax | K-Means | DBSCAN |
|:---|:---|:---|:---|:---|
| jazz.00021.wav | jazz | rock | disco | rock |
| metal.00060.wav | metal | metal | metal | rock |
| jazz.00013.wav | jazz | jazz | jazz | jazz |
| classical.00036.wav | classical | classical | jazz | classical |
| hiphop.00011.wav | hiphop | hiphop | country | country |

The examples show the same pattern as the aggregate metrics: softmax predicts the correct genre most often, K-Means is sometimes correct but confuses neighboring genres, and DBSCAN frequently mislabels clips because of its noisy cluster structure.

---

## 3. Data Structures and Algorithms

### Data structures used

- **Pandas `DataFrame` / `Series`**: loading the CSV data, storing features and labels, dropping columns, and accessing rows.
- **NumPy arrays**: scaled feature matrices, PCA-reduced features, target arrays, model weights (`self.w_`), cluster label/name arrays, and distance arrays.
- **Python lists**: split/model evaluation pairs, candidate hyperparameter lists (`alphas`, `min_samples_values`, `quantiles`), and feature column lists.
- **Tuples**: storing the best model configuration during validation tuning (`best_lasso`, `best_km`, `best_db`).
- **`BatchGD` class**: stores `X_`, `y_`, `w_`, `intercept_`, and `coef_` and implements `fit` and `predict`.

### Algorithms used

- **Linear Regression** — ordinary least squares closed-form solution (via scikit-learn).
- **Lasso Regression (L1)** — linear regression with an L1 penalty on weights, solved by scikit-learn's Lasso coordinate-descent solver; regularization strength tuned on validation.
- **Batch Gradient Descent** — custom implementation using the full training batch for each weight update.
- **Stochastic Gradient Descent** — scikit-learn `SGDRegressor` with no penalty and fixed random seed.
- **StandardScaler / MinMaxScaler** — feature/target scaling, fit on training data only.
- **PCA** — linear dimensionality reduction via scikit-learn `PCA`, retaining 95% explained variance.
- **Softmax Regression** — multinomial logistic regression optimized with L-BFGS.
- **K-Means** — centroid-based clustering fit on PCA-reduced training features; clusters labeled by majority class and predicted using nearest centroid.
- **DBSCAN** — density-based clustering with `eps` candidates from k-nearest-neighbour distance quantiles and `min_samples` tuning; prediction via nearest core training point.
- **Evaluation metrics** — MSE, R², accuracy, macro/weighted precision, recall, F1-score, and confusion matrices.

---

## 4. Assumptions, Details, and Notes

- `random_state=42` is used for all splits and randomized models to make results reproducible.
- All scalers and PCA are fit only on the training data to avoid leakage.
- Clustering models (K-Means and DBSCAN) are fit without labels; training labels are used only afterward to label clusters by majority class.
- Hyperparameters are tuned using the validation set, and the test set is used only for final evaluation.
- The batch and stochastic gradient models are trained on MinMax-scaled features and targets for numerical stability (unscaled inputs caused overflow at large learning rates).
- Lasso uses standardized features because its L1 penalty is scale-dependent.
- DBSCAN noise points do not belong to any cluster and are ignored when computing majority labels; they are not assigned their own class.