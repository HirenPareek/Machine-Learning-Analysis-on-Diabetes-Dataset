# Diabetes Progression Analysis & Risk Classification

An end-to-end machine learning project using **scikit-learn's Diabetes dataset**. The notebook explores continuous disease-progression prediction, median-based binary classification, dimensionality reduction, clustering, tree-based methods, and a neural network.

> **Important:** This is an educational machine learning exercise. The binary “low/high progression” label is created from the dataset's median target value; it is not a medical diagnosis, a validated diabetes-risk score, or a clinical decision-support system.

## Project overview

The project uses the built-in `load_diabetes()` dataset from scikit-learn. It contains **442 observations**, **10 numerical features**, and a continuous target representing a quantitative measure of disease progression one year after baseline.

The ten input features are:

`age`, `sex`, `bmi`, `bp`, `s1`, `s2`, `s3`, `s4`, `s5`, and `s6`.

No external CSV is required; the dataset is loaded directly through scikit-learn.

## Objectives

- Inspect the dataset and assess feature multicollinearity with the Variance Inflation Factor (VIF).
- Compare regression models using cross-validation and bootstrap out-of-bag evaluation.
- Convert the continuous target into two classes and compare supervised classifiers.
- Visualize the data with Principal Component Analysis (PCA).
- Explore hierarchical and K-Means clustering.
- Inspect decision-tree and random-forest structures.
- Evaluate a Multilayer Perceptron (MLP) neural network.

## Workflow and methods

| Stage | Methods / configuration | Evaluation or output |
|---|---|---|
| Data inspection | `load_diabetes()`, pandas | Dataset dimensions, feature and target inspection |
| Multicollinearity | Variance Inflation Factor | VIF for each of the 10 features |
| Regression | Linear Regression, Lasso (`alpha=0.1`), Ridge (`alpha=0.1`), Polynomial Regression (degree 2) | 5-fold shuffled K-Fold CV, LOOCV, 200 bootstrap OOB resamples, R² and adjusted R² |
| Binary classification | Logistic Regression, KNN (`k=5`), RBF SVM, Gaussian Naive Bayes | Accuracy, precision, recall, F1-score and confusion matrices |
| Dimensionality reduction | StandardScaler + PCA (`n_components=2`) | 2D projection and explained variance |
| Hierarchical clustering | Ward linkage | Dendrogram |
| K-Means clustering | `k=2` through `k=10`; `n_init=10`, `random_state=42` | Elbow / inertia curve, silhouette, Calinski-Harabasz and Davies-Bouldin scores |
| Tree-based models | Decision Tree (`max_depth=4`), Random Forest (100 trees, `max_depth=4`) | Classification metrics and tree visualizations |
| Neural network | MLP (`hidden_layer_sizes=(16, 8)`, ReLU, `max_iter=1000`) | Accuracy, precision, recall and F1-score |

### Binary target construction

The original target is continuous, so the notebook derives a binary label using its median:

- **Class 0 — Low/Stable Progression:** target value is less than or equal to the median.
- **Class 1 — High Progression:** target value is greater than the median.

For classification, the notebook uses a **70/30 train-test split** with `random_state=42`. Features are standardized by fitting `StandardScaler` on the training set and transforming the test set.

## Results

The tables below reproduce the results recorded in the notebook. Metrics are specific to the current notebook configuration and split; they should not be interpreted as expected performance on other datasets.

### Regression comparison

Lower MSE is better.

| Model | 5-Fold MSE | LOOCV MSE | Bootstrap OOB MSE |
|---|---:|---:|---:|
| Linear Regression | 3015.3817 | **3001.7528** | 3053.7711 |
| Lasso (L1) | 3023.7149 | 3019.5006 | 3054.3436 |
| Ridge (L2) | **3013.8106** | 3004.6166 | **3038.5627** |
| Polynomial Regression | 3692.1358 | 3427.0293 | 4340.0574 |

Ridge has the lowest 5-fold and bootstrap OOB MSE, while Linear Regression has the lowest LOOCV MSE. Polynomial Regression performs worse on all three reported MSE measures in this run.

### Regression R² scores

| Model | R² | Adjusted R² |
|---|---:|---:|
| Linear Regression | 0.478470 | 0.466370 |
| Lasso (L1) | 0.477407 | 0.465281 |
| Ridge (L2) | **0.479076** | **0.466990** |
| Polynomial Regression | 0.365770 | 0.254146 |

### Binary classification comparison

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| **Gaussian Naive Bayes** | **0.8195** | **0.8136** | 0.7869 | **0.8000** |
| Decision Tree (depth=4) | 0.7895 | 0.7463 | 0.8197 | 0.7813 |
| Logistic Regression | 0.7744 | 0.7460 | 0.7705 | 0.7581 |
| Random Forest (100 trees) | 0.7744 | 0.7385 | 0.7869 | 0.7619 |
| Neural Network (MLP) | 0.7669 | 0.7273 | 0.7869 | 0.7559 |
| Support Vector Machine (RBF) | 0.7594 | 0.6933 | **0.8525** | 0.7647 |
| K-Nearest Neighbors | 0.7068 | 0.6774 | 0.6885 | 0.6829 |

**Key observations**

- Gaussian Naive Bayes achieved the highest accuracy (**81.95%**) and F1-score (**0.8000**) in the recorded comparison.
- The RBF Support Vector Machine achieved the highest recall (**0.8525**).
- The Decision Tree achieved an accuracy of **78.95%** and recall of **81.97%**.
- The MLP run emitted a scikit-learn convergence warning because it reached the configured maximum of 1,000 iterations without convergence. Its displayed metrics are included for completeness.

### Multicollinearity (VIF)

The largest VIF values were observed for several serum measurements, indicating substantial multicollinearity among some predictors.

| Feature | VIF |
|---|---:|
| s1 | 59.20 |
| s2 | 39.19 |
| s3 | 15.40 |
| s5 | 10.08 |
| s4 | 8.89 |
| bmi | 1.51 |
| s6 | 1.48 |
| bp | 1.46 |
| sex | 1.28 |
| age | 1.22 |

### PCA and clustering

- The first principal component explains approximately **40.24%** of the variance and the second explains **14.92%**. Together, the first two components explain approximately **55.17%**.
- The 2D PCA scatter plot shows some regional separation between the median-derived classes, but also noticeable overlap. It is a visualization, not evidence of reliable class separation.
- In the plotted K-Means search (`k=2` to `k=10`), the silhouette curve is highest at `k=2`. The notebook also compares `k=3` and `k=4` using three cluster metrics:

| Number of clusters | Silhouette (higher is better) | Calinski-Harabasz (higher is better) | Davies-Bouldin (lower is better) |
|---:|---:|---:|---:|
| 3 | **0.1535** | **117.46** | 1.9826 |
| 4 | 0.1372 | 98.19 | **1.9769** |

These results suggest only modest cluster separation. The metrics do not identify a single universally best cluster count, so clustering should be treated as exploratory.

## Visual results

The figures below are included in the `assets/` folder and are referenced with repository-relative paths, so they will render when the folder is pushed to GitHub.

### VIF analysis

![Variance Inflation Factor results](assets/vif-analysis.webp)

### Regression evaluation

![Regression cross-validation results](assets/regression-cross-validation.webp)

![Regression R-squared results](assets/regression-r2-scores.webp)

### PCA projection

![PCA projection of the Diabetes dataset](assets/pca-projection.webp)

### K-Means clustering

![K-Means elbow and silhouette analysis](assets/kmeans-elbow-silhouette.webp)

![K-Means cluster metric comparison](assets/clustering-metrics.webp)

### Tree-based classifiers

![Decision Tree and Random Forest evaluation](assets/tree-model-metrics.png)

![Decision Tree structure](assets/decision-tree-visualization.webp)

![Three estimators from the Random Forest](assets/random-forest-trees.webp)

### Overall classification comparison

![Classification model comparison](assets/classification-model-comparison.webp)

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/<your-repository>.git
cd <your-repository>
```

Replace the placeholders with your GitHub username and repository name.

### 2. Create and activate a virtual environment (recommended)

```bash
python -m venv .venv
```

Activate it:

- **Windows (PowerShell):** `.venv\Scripts\Activate.ps1`
- **macOS / Linux:** `source .venv/bin/activate`

### 3. Install dependencies

```bash
pip install numpy pandas scikit-learn statsmodels scipy matplotlib seaborn jupyter
```

### 4. Run the notebook

```bash
jupyter notebook Diabetes_Progress_Risk.ipynb
```

Run the notebook cells from top to bottom to reproduce the analysis and visualizations.

## Repository structure

```text
.
├── README.md
├── Diabetes_Progress_Risk.ipynb
└── assets/
    ├── vif-analysis.webp
    ├── regression-cross-validation.webp
    ├── regression-r2-scores.webp
    ├── pca-projection.webp
    ├── kmeans-elbow-silhouette.webp
    ├── clustering-metrics.webp
    ├── tree-model-metrics.png
    ├── decision-tree-visualization.webp
    ├── random-forest-trees.webp
    └── classification-model-comparison.webp
```

## Tools and libraries

- **Python** — project language
- **NumPy** and **pandas** — numerical operations and data handling
- **scikit-learn** — dataset loading, preprocessing, models, validation and metrics
- **statsmodels** — VIF calculation
- **SciPy** — hierarchical clustering
- **Matplotlib** and **Seaborn** — plots and visualizations
- **Jupyter Notebook** — interactive project workflow

## Limitations and notes

- The classification target is derived from the median of a continuous progression measure. It is not a native diabetes diagnosis label.
- The train/test scores represent one 70/30 split using `random_state=42`; broader validation would be needed before drawing general conclusions.
- Model selection, hyperparameter tuning, and threshold selection are exploratory rather than clinically validated.
- The MLP did not converge within the configured 1,000 iterations in the recorded run.
- The notebook evaluates several different learning tasks. Regression, classification, PCA, and clustering scores measure different things and should not be compared directly.

## License

No license is specified in the supplied notebook. Add a `LICENSE` file before treating this repository as open source.
