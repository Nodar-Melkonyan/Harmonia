# Hyperparameter tuning of the eight classifiers

## 1. Method

- **Nested cross-validation.** 20 stratified 80/20 outer splits (the same splits as the main comparison). On each training part, a 5-fold inner CV picks the parameters; the outer test part is never used for choosing them.
- **Search.** Random search (20 candidates) for RF, Gradient Boosting, MLP and SVM; exhaustive grid for k-NN, Naive Bayes, Logistic Regression and LDA. Selection metric: accuracy.
- **Scaling** is done inside the pipeline, so no test statistics leak.

```python
# one outer split (simplified; full code in tune_classifiers.py)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                          random_state=split, stratify=y)
search = RandomizedSearchCV(pipeline, space, n_iter=20, cv=5,
                            scoring="accuracy", random_state=42)
search.fit(X_tr, y_tr)                       # tuning sees training data only
acc = accuracy_score(y_te, search.predict(X_te))
```

## 2. Hyperparameters before and after tuning

Only parameters that changed are listed; all others keep the scikit-learn default.

| Classifier | Parameter | Default | Tuned | Searched range |
|---|---|---|---|---|
| Random Forest | `n_estimators` | 350 | 100 | 100, 200, 350, 500 |
| | `max_depth` | None | 20 | None, 10, 20, 30 |
| | `max_features` | sqrt | log2 | sqrt, log2, None |
| Gradient Boosting | `max_depth` | 3 | 5 | 2, 3, 5 |
| | `subsample` | 1.0 | 0.7 | 0.7, 1.0 |
| | `min_samples_leaf` | 1 | 5 | 1, 5 |
| k-NN | `n_neighbors` | 6 | 5 | 1–21 |
| | `weights` | uniform | distance | uniform, distance |
| MLP | `alpha` | 1e-4 | 1e-2 | 1e-5 … 1e-2 |
| | `learning_rate_init` | 1e-3 | 1e-2 | 1e-3, 1e-2 |
| Naive Bayes | `var_smoothing` | 1e-9 | 1e-5 | 1e-11 … 1e-5 |
| Logistic Regression | `C` | 1 | 100 | 1e-3 … 1e3 |
| SVM (RBF) | `C` | 1 | 10 | 0.1 … 1000 |
| | `gamma` | scale | 0.1 | scale, 0.01 … 10 |
| LDA | `solver` | svd | svd | svd, lsqr, eigen (+ shrinkage) |

Unchanged: GB `n_estimators=100`, `learning_rate=0.1`; MLP `hidden_layer_sizes=(100, 50)`, `relu`; RF `min_samples_leaf=1`, `min_samples_split=2`.

## 3. Results

Accuracy, mean ± SD over 20 splits.

| Classifier | Default | Tuned, nested CV (unbiased) | Tuned, rerun on same splits (figure below) |
|---|---|---|---|
| **Random Forest** | 0.951 ± 0.007 | **0.953 ± 0.009** | **0.956 ± 0.007** |
| SVM (RBF) | 0.931 ± 0.010 | 0.950 ± 0.010 | 0.952 ± 0.010 |
| Neural network (MLP) | 0.936 ± 0.012 | 0.950 ± 0.011 | 0.948 ± 0.010 |
| Gradient Boosting | 0.947 ± 0.009 | 0.949 ± 0.009 | 0.946 ± 0.022 |
| Logistic Regression | 0.911 ± 0.009 | 0.933 ± 0.007 | 0.934 ± 0.007 |
| k-NN | 0.897 ± 0.012 | 0.917 ± 0.008 | 0.918 ± 0.010 |
| LDA | 0.903 ± 0.013 | 0.903 ± 0.013 | 0.903 ± 0.013 |
| Naive Bayes | 0.619 ± 0.175 | 0.863 ± 0.019 | 0.863 ± 0.019 |

![Tuned algorithm comparison](algorithm_comparison_accuracy_tuned.png)

- The **nested-CV column is the unbiased estimate**. The rerun column uses parameters selected on all the data and then tested on the same splits, so it is slightly optimistic.
- Tuning mainly helped the classifiers whose defaults were poorly matched to the data: Naive Bayes (+0.244, the default was unstable on zero-inflated features), SVM, Logistic Regression and k-NN (about +0.02).
- RF and Gradient Boosting gained about +0.002 and LDA nothing: their defaults were already near the optimum.

## 4. Why Random Forest

After tuning, RF has the highest mean accuracy, macro-F1 (0.918) and balanced accuracy (0.914). The MLP, SVM and Gradient Boosting are within 0.4 percentage points, and paired Wilcoxon tests do not separate them from RF after correcting for seven comparisons (p = 0.24, 0.12, 0.015; threshold ≈ 0.007). RF is clearly better than k-NN, Logistic Regression, LDA and Naive Bayes (p ≤ 0.0001). Among the tied classifiers, RF is chosen for its robustness to hyperparameters, no need for feature scaling, and native feature importances.

## 5. Code

Tuned configurations (as used in `compare_algorithms.py --tuned` and `rf_classifier.py --tuned`):

```python
RandomForestClassifier(n_estimators=100, max_depth=20, max_features="log2",
                       min_samples_leaf=1, min_samples_split=2, random_state=42)
GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=5,
                           subsample=0.7, min_samples_leaf=5, random_state=42)
KNeighborsClassifier(n_neighbors=5, p=2, weights="distance")
MLPClassifier(hidden_layer_sizes=(100, 50), activation="relu", alpha=0.01,
              learning_rate_init=0.01, max_iter=500, early_stopping=True, random_state=42)
GaussianNB(var_smoothing=1e-5)
LogisticRegression(C=100, max_iter=1000, random_state=42)
SVC(kernel="rbf", C=10, gamma=0.1, random_state=42)
LinearDiscriminantAnalysis(solver="svd")
```

Reproduce:

```bash
python tune_classifiers.py "<processed_dir>" --outer 20      # nested-CV tuning
python compare_algorithms.py "<processed_dir>" --tuned       # comparison with tuned parameters
python rf_classifier.py "<processed_dir>" --tuned            # Random Forest analysis
```

Limitations: the clusters were derived from the same 8 features, so accuracy measures how recoverable the clusters are, not their validity; repeated splits overlap, so p-values are descriptive.
