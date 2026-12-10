# Project 1A: House Price Predictor (Regression)

**Stage:** 1 — Foundations & Tabular Data (Beginner)\
**Core Concepts:** Data cleaning, distribution inspection, feature encoding & scaling, Linear/Ridge/Lasso regression, regularization, RMSE & MAE evaluation.

---

## 1. Objective

Build a clean, reproducible regression pipeline that predicts house prices from tabular property features. Instead of jumping straight to complex models, the goal is to master the fundamentals:

1. Inspecting target and feature distributions.
2. Handling missing values, outliers, and categorical features without data leakage.
3. Fitting and comparing **Linear Regression**, **Ridge ($L_2$)**, and **Lasso ($L_1$)** baselines.
4. Evaluating performance using **RMSE**, **MAE**, and **$R^2$**, and inspecting residuals.

---

## 2. Recommended Datasets

* **Ames Housing / Kaggle House Prices (Advanced Regression Techniques)** — Great for practicing messy missing values and many categorical/numeric features.
* **California Housing (`sklearn.datasets.fetch_california_housing`)** — Clean, built into `scikit-learn`, fast to run if you want to focus purely on modeling and metrics first.

---

## 3. Two-Phase Implementation Plan

Complete Phase 1 to establish a correct, leakage-safe baseline. Then complete Phase 2 to diagnose model behavior, interpret results, and make the findings reproducible.

### Phase 1: Dataset, preprocessing, and baseline comparison

#### Step 1: Choose and load a dataset

Choose one dataset before starting:

* **Ames Housing / Kaggle House Prices**: load `train.csv`, predict `SalePrice`, and exclude the identifier column `Id`.
* **California Housing**: load with `fetch_california_housing`; adapt the code because its target and feature columns differ and there is no `SalePrice` or `Id` column.

Record the dataset source, target, row and feature counts, and columns excluded from modeling.

#### Step 2: Inspect and split the data (prevent leakage)

Inspect the dataset shape, column types, missing-value counts, and summary statistics. Plot the target distribution. For Ames, compare the target before and after `np.log1p` and decide whether the log target is appropriate.

Split into train and test sets before imputing, scaling, encoding, or selecting features. Use an 80/20 split with a fixed `random_state`. Keep the test set untouched until final evaluation. Perform tuning and model selection using only the training set.

#### Step 3: Review feature types and missing values

Separate numeric and categorical columns, and identify ordinal features whose categories have a meaningful order. Distinguish unknown missing values from structural absence (for example, a property with no garage). Encode structural absence explicitly where the dataset supports that meaning; handle other missing categorical values separately. Document dataset-specific decisions.

Scatter-plot important numeric features against the target (for example, living area versus sale price for Ames). Investigate extreme observations before deciding whether they are errors; do not remove unusual rows without justification.

#### Step 4: Build a preprocessing pipeline

Use `ColumnTransformer` and `Pipeline` so transformations are learned only from training data and refitted within each cross-validation fold:

* **Numeric features**: median imputation, then standard scaling.
* **Categorical features**: explicit handling of structural absence and other missing values, then `OneHotEncoder(handle_unknown="ignore")`.

Keep preprocessing inside each model pipeline and use the same split and preprocessing definition for all models.

#### Step 5: Fit and evaluate baseline models

Compare three models on the same data:

1. **Linear Regression (OLS)**: Unregularized baseline minimizing the sum of squared residuals:

   $$
   \min_{\mathbf{w}, b} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2
   $$
2. **Ridge Regression ($L_2$)**: Adds a penalty proportional to the sum of squared weights to shrink coefficients and reduce variance:

   $$
   \min_{\mathbf{w}, b} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2 + \alpha \sum_{j=1}^{p} w_j^2
   $$
3. **Lasso Regression ($L_1$)**: Adds a penalty proportional to the absolute values of weights, which can drive unimportant feature weights to zero (feature selection):

   $$
   \min_{\mathbf{w}, b} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2 + \alpha \sum_{j=1}^{p} |w_j|
   $$

Use `RidgeCV` and `LassoCV` (or a pipeline-aware `GridSearchCV`) to tune $\alpha$ via cross-validation on the training set.

* **MAE (Mean Absolute Error)**: Average absolute error in the original target units.

  $$
  \text{MAE} = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|
  $$
* **RMSE (Root Mean Squared Error)**: Penalizes large errors more heavily than MAE; useful when big misses are costly.

  $$
  \text{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}
  $$
* **$R^2$ (Coefficient of Determination)**: Proportion of variance in house prices explained by the model.

If the target was log-transformed, inverse-transform predictions and actual values consistently before calculating metrics. Check for predictions below zero and document how they are reported or handled; do not silently modify them. Record selected alpha values for Ridge and Lasso.

### Phase 2: Diagnostics, interpretation, and reproducibility

#### Step 6: Inspect errors and residuals

Plot predicted versus actual values with a diagonal reference line. Plot residuals (`actual - predicted`) versus predicted values and look for curvature or changing variance. List the ten largest absolute errors with actual and predicted values, then check for shared features or data-quality issues.

#### Step 7: Interpret coefficients

Inspect the strongest positive and negative Ridge/Lasso coefficients and identify which Lasso coefficients are zero. Recover transformed feature names from the fitted preprocessing pipeline so one-hot encoded columns map back to their source features or categories. Explain that numeric coefficients are in standardized feature units and are not causal effects. Check whether signs and magnitudes seem plausible for the dataset.

#### Step 8: Record results and reproducibility details

Create a results table with dataset, target transform, model, selected alpha where applicable, RMSE, MAE, and R². Record the random seed, split strategy, feature handling decisions, and limitations. Confirm that the test set was used only for final evaluation and that all learned preprocessing and tuning stayed within training data.

---

## 4. Starter Python Template

The template below is configured for the Ames/Kaggle `train.csv` dataset. Update its loading, target, excluded columns, and inverse target transform if using California Housing. It also uses a single constant fill value for categorical nulls; adapt this preprocessing when you can distinguish structural absence (such as no garage) from genuinely unknown values.

```python
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. Load dataset (replace path with your CSV)
df = pd.read_csv("train.csv")
TARGET = "SalePrice"

X = df.drop(columns=[TARGET, "Id"], errors="ignore")
y = np.log1p(df[TARGET])  # log-transform skewed target

# 2. Split before any preprocessing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Separate feature types
num_cols = X_train.select_dtypes(include=["number"]).columns.tolist()
cat_cols = X_train.select_dtypes(exclude=["number"]).columns.tolist()

# 4. Build preprocessing pipeline
num_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

cat_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
    ("encoder", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("num", num_pipe, num_cols),
    ("cat", cat_pipe, cat_cols),
])

# 5. Define baseline models
models = {
    "Linear Regression": LinearRegression(),
    "Ridge": RidgeCV(alphas=np.logspace(-3, 3, 25), cv=5),
    "Lasso": LassoCV(alphas=np.logspace(-4, 1, 25), cv=5, max_iter=10000, random_state=42),
}

# 6. Train & evaluate in original dollar scale
results = []
for name, model in models.items():
    pipe = Pipeline([
        ("prep", preprocessor),
        ("model", model),
    ])
    pipe.fit(X_train, y_train)
    preds = np.expm1(pipe.predict(X_test))
    actual = np.expm1(y_test)

    rmse = np.sqrt(mean_squared_error(actual, preds))
    mae = mean_absolute_error(actual, preds)
    r2 = r2_score(actual, preds)
    results.append({"Model": name, "RMSE": round(rmse, 2), "MAE": round(mae, 2), "R2": round(r2, 4)})

print(pd.DataFrame(results).sort_values("RMSE"))
```

---

## 5. Checklist Before Moving On to Project 1B

* \[ \] Chose the dataset and recorded its source, target, row count, feature count, and excluded columns.
* \[ \] Plotted the target distribution; for Ames, compared it before and after `np.log1p` and recorded whether the log transform was used.
* \[ \] Reviewed feature types and missing values, including documented handling of structural absence versus unknown values where applicable.
* \[ \] Verified zero data leakage (all imputers/scalers/encoders live inside a `Pipeline`).
* \[ \] Compared Linear, Ridge, and Lasso on RMSE, MAE, and $R^2$ in original target units, with alpha values recorded for Ridge and Lasso.
* \[ \] Checked predicted-versus-actual and residual plots, and listed the ten largest absolute error cases.
* \[ \] Identified Lasso's zeroed features and inspected strong Ridge/Lasso coefficients using transformed feature names.
* \[ \] Recorded split settings, target transform, modeling decisions, limitations, and confirmed the test set was used only for final evaluation.
