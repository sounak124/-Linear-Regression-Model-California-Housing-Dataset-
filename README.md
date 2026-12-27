# California House Price Predictor (Linear Regression)

An end-to-end machine learning project that loads, explores, models, evaluates, and serves predictions on the **California Housing** dataset using `scikit-learn`'s `LinearRegression`. Built for **Maincrafts Technology — AI & ML Task 1**.

## How the Project Works

1. **Data Loading & Local Caching**
   - Loads the California Housing dataset (`20,640` 1990 U.S. Census block groups, `8` numeric features, target `MedHouseVal` in `$100,000` units) via `fetch_california_housing(as_frame=True, data_home="data")`.
   - Caches the dataset locally in `data/` for reproducible offline runs.

2. **Exploratory Data Analysis (EDA) & Quality Checks**
   - Verifies completeness (`0` missing values, `0` exact duplicate rows across all `9` columns).
   - Audits census boundary caps and outliers: `965` targets right-censored at `5.00001` (`$500,001`), `1,273` `HouseAge` values capped at `52.0`, plus extreme right-tail block groups (`69` with `AveRooms > 20`, `37` with `AveOccup > 10`).
   - Generates distribution histograms with KDE overlays (`figures/eda_distributions.png`) and a Pearson correlation matrix paired with a California spatial map (`figures/eda_correlations_geo.png`).

3. **Leak-Free Splitting & Cross-Validation Benchmarks**
   - Splits `X` and `y` into **80% training (`16,512` rows)** and **20% held-out test (`4,128` rows)** (`random_state=42`) **before** fitting any scalers or quantile clippers.
   - Evaluates feature selection, scaling, L2 regularization (`Ridge`), domain feature engineering (`BedroomsPerRoom`, `HouseholdsEst`, `LogMedInc`), degree-2 polynomial expansion with fold-safe `QuantileClipper(0.5%, 99.5%)`, and `HistGradientBoostingRegressor` via 5-fold cross-validation on `X_train` only.

4. **Training, Diagnostics & Model Persistence**
   - Fits the baseline `LinearRegression()` model on `X_train` and evaluates `MAE`, `RMSE` (`root_mean_squared_error`), and `R²` on train and test splits.
   - Plots standardized feature coefficients (`figures/feature_coefficients.png`) alongside Actual vs. Predicted scatter, Residuals vs. Predicted, and Residual Distribution charts (`figures/model_diagnostics.png`), plus price-tier slice error analysis.
   - Saves the trained model to `house_price_model.pkl` and summary metadata/medians to `model_metadata.json`, verified via reload assertions.

5. **Interactive Prediction UI (`predict_ui.py`) & Report**
   - `predict_ui.py` loads `house_price_model.pkl` and `model_metadata.json` to predict median house values for custom inputs or built-in neighborhood presets (`Dataset Median`, `Bay Area Affluent`, `Coastal SoCal`, `Central Valley`) via a Tkinter GUI or CLI flags.
   - Summarizes findings, metrics, diagnostic plots, and improvement ideas in a 4-slide PDF report (`task1_ml_linear_regression_report.pdf`).

## Key Results

### Baseline `LinearRegression` Performance
| Split | MAE ($100k) | MAE (USD) | RMSE ($100k) | RMSE (USD) | R² |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train (`80%`, `N = 16,512`) | 0.5286 | $52,863 | 0.7197 | $71,968 | 0.6126 |
| Test (`20%`, `N = 4,128`) | 0.5332 | $53,320 | 0.7456 | $74,558 | 0.5758 |

### 5-Fold Cross-Validation Comparison (`X_train` Only)
| Model / Pipeline | CV MAE | CV RMSE | CV R² |
| --- | ---: | ---: | ---: |
| Baseline `LinearRegression` (8 raw features) | 0.5291 | 0.7205 | 0.6115 |
| Pruned `LinearRegression` (drop `AveBedrms` & `Population`) | 0.5429 | 0.7321 | 0.5989 |
| `StandardScaler` + `Ridge(alpha=10)` | 0.5290 | 0.7205 | 0.6115 |
| Unclipped Domain Ratios + `Poly(deg=2)` + `Ridge(alpha=25)` | 0.4403 | 0.7716 | 0.4914 |
| Clipped (`0.5%–99.5%`) Domain Ratios + `Poly(deg=2)` + `Ridge(alpha=25)` | 0.4199 | 0.5928 | 0.7370 |
| Benchmark: `HistGradientBoostingRegressor` | 0.3165 | 0.4736 | 0.8322 |

**Main Takeaways:**
- `MedInc` (`r = 0.6881`) is the strongest linear predictor, while `Latitude`/`Longitude` (`r = -0.92`) and `AveRooms`/`AveBedrms` (`r = 0.85`) exhibit strong multicollinearity.
- Baseline OLS underfits non-linear coastal pricing and struggles on high-value/capped blocks (`>= $450k` tier `MAE = 1.4895` vs `$150k–$300k` tier `MAE = 0.3937`) and extreme outliers (`idx=1979` with `AveRooms = 132.533` predicts `11.500` vs `1.625` actual).
- Fold-safe quantile clipping + engineered ratios + polynomial terms lift linear `CV R²` to `0.7370`, while `HistGradientBoostingRegressor` reaches `0.8322`.

## Project Structure

```text
.
├── data/                                   # Local scikit-learn dataset cache
├── figures/                                # Generated EDA & diagnostic PNG charts
│   ├── eda_distributions.png
│   ├── eda_correlations_geo.png
│   ├── feature_coefficients.png
│   └── model_diagnostics.png
├── task1_ml_linear_regression.ipynb        # Executed end-to-end ML notebook
├── task1_ml_linear_regression_report.pdf   # 4-slide PDF summary report
├── house_price_model.pkl                   # Serialized baseline LinearRegression model
├── model_metadata.json                     # Feature list, test metrics, and training medians
├── predict_ui.py                           # Tkinter GUI & CLI prediction tool
└── requirements.txt                        # Pinned virtual environment dependencies
```

## Setup & Usage

### 1. Create Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the Notebook
```bash
jupyter notebook task1_ml_linear_regression.ipynb
```

### 3. Predict House Prices with the UI / CLI
Launch the desktop GUI:
```bash
python predict_ui.py
```

Or run in terminal mode:
```bash
python predict_ui.py --cli
python predict_ui.py --preset "Bay Area Affluent"
```
Available presets: `"Dataset Median"`, `"Bay Area Affluent"`, `"Coastal SoCal"`, `"Central Valley"`.
