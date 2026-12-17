# SkyFare AI — Flight Fare Prediction System

An end-to-end machine learning web application that estimates domestic Indian flight ticket fares (in INR) using historical itinerary records, a tuned **Extra Trees Regressor** pipeline, and a visionOS/macOS-inspired **Liquid Glass** Streamlit interface.

---

## Key Features

- **Liquid Glass Interface (`app.py`):** Translucent frosted glass panels, deep midnight ambient canvas, floating pill segmented navigation (**Flight Estimator**, **Model & Data Insights**, **Methodology**), rounded translucent inputs, and pill-shaped action buttons.
- **Interactive Fare Estimator:** Input airline, source/destination cities, fare/cabin info, journey date, stops, departure/arrival times, overnight arrival flag, and duration (or auto-calculate duration from departure/arrival times), plus one-click **Quick Sample Flights** presets.
- **Input Validation & Safety:** Graceful validation via `src/prediction.py` (`FlightFareValidationError`), same-city guards, duration bounds, and dynamic historical-extrapolation notices for dates outside March–June 2019.
- **Model & Data Insights:** Interactive dark-mode Plotly Top-15 Feature Importance chart alongside saved Phase 2 EDA and Phase 4 model evaluation visuals.

---

## Final Project Directory Structure

```text
Flight_Fare_Prediction/
├── .streamlit/
│   └── config.toml               # Dark theme base config for native Streamlit controls
├── app.py                        # Interactive Streamlit Liquid Glass web application
├── requirements.txt              # Pinned Python dependencies
├── README.md                     # Project documentation and usage guide
├── data/
│   ├── raw/                      # Original Kaggle Excel files (read-only)
│   │   ├── Data_Train.xlsx
│   │   ├── Test_set.xlsx
│   │   └── Sample_submission.xlsx
│   └── processed/                # Cleaned CSV datasets generated in Phase 3
│       ├── train_cleaned.csv
│       └── test_cleaned.csv
├── models/                       # Persisted production model & metadata
│   ├── flight_fare_model.joblib
│   └── model_metadata.json
├── src/
│   ├── data_preprocessing.py     # Cleaning, standardization & feature engineering
│   ├── model_training.py         # 11-model benchmark, 5-fold CV, tuning & persistence
│   └── prediction.py             # Input validation & inference pipeline
├── notebooks/                    # Reserved directory for optional notebooks
└── assets/                       # Generated EDA & model evaluation plots (9 PNGs)
    ├── eda_01_price_distribution.png
    ├── eda_02_airline_prices.png
    ├── eda_03_route_analysis.png
    ├── eda_04_journey_analysis.png
    ├── eda_05_duration_vs_price_scatter.png
    ├── eda_06_correlation_and_additional_info.png
    ├── model_01_comparison.png
    ├── model_02_actual_vs_predicted.png
    └── model_03_feature_importance.png
```

---

## Dataset Source & Description

- **Source:** Kaggle Flight Fare Prediction dataset (`data/raw/`):
  - `Data_Train.xlsx`: **10,683 rows × 11 columns** (`Airline`, `Date_of_Journey`, `Source`, `Destination`, `Route`, `Dep_Time`, `Arrival_Time`, `Duration`, `Total_Stops`, `Additional_Info`, `Price`).
  - `Test_set.xlsx`: **2,671 rows × 10 columns** (same input features without `Price`).
  - `Sample_submission.xlsx`: **2,671 rows × 1 column** (`Price` submission format template).
- **Cleaned Training Dataset (`data/processed/train_cleaned.csv`):** **10,462 rows × 16 columns** after dropping 1 missing-value row, removing 220 exact raw duplicate rows, standardizing `"New Delhi"` → `"Delhi"` and `"No Info"` → `"No info"`, imputing implausible `< 30m` multi-stop durations using training-only stop medians, and engineering 15 structured features.

---

## Machine Learning Methodology & Model Performance

1. **Dataset Inspection & EDA:** Audited data types, skewness (`+1.81` right-skewed `Price` from ₹1,759 to ₹79,512), seasonal `Delhi` vs. `New Delhi` split, and the `"5m"` duration anomaly.
2. **Preprocessing Pipeline (`src/data_preprocessing.py`):** Extracted `Journey_Day`, `Journey_Month`, `Journey_Weekday`, `Is_Weekend`, `Dep_Hour`, `Dep_Min`, `Arrival_Hour`, `Arrival_Min`, `Arrival_Next_Day`, `Duration_Mins`, and `Total_Stops_Num`.
3. **Model Benchmarking & Tuning (`src/model_training.py`):** Evaluated 11 regression models on an identical 80/20 split (8,369 train / 2,093 validation) and 5-fold cross-validation using leak-free `ColumnTransformer` (`OneHotEncoder(handle_unknown="ignore")` + `StandardScaler`) pipelines, then refitted the winning pipeline on all **10,462** cleaned rows.

### Winning Model Metrics (`Extra Trees (Tuned)`)
- **Hyperparameters:** `n_estimators=150`, `max_depth=25`, `min_samples_split=5`, `min_samples_leaf=1`, `max_features=1.0`
- **Hold-out Validation $R^2$:** `0.8958` (~89.6% variance explained)
- **Hold-out Validation RMSE:** `₹ 1,473.86`
- **Hold-out Validation MAE:** `₹ 636.90` (`MAPE = 7.31%`)
- **5-Fold Cross-Validation RMSE:** `₹ 1,480.37 ± 219.68`

---

## Known Dataset Limitations

- **Historical & Seasonal Window:** Training records span **March 1 – June 27, 2019** only. Predictions for other years or months (July–February) are extrapolations and do not reflect inflation, fuel-cost shifts, airline closures/mergers, or live seasonal demand.
- **Missing Dynamic Pricing Signals:** Real-world ticket prices vary heavily by booking lead time (days before departure), seat inventory, and fare class—factors absent from this dataset (causing price spreads across identical schedules).
- **Route Corridor Coverage:** Historical records cover 5 Indian domestic corridors (`Delhi → Cochin`, `Kolkata → Banglore`, `Banglore → Delhi`, `Mumbai → Hyderabad`, `Chennai → Kolkata`); other pairs extrapolate from learned city and schedule features.

> **Disclaimer:** SkyFare AI provides educational statistical estimates based on historical 2019 data, not live airline fare quotations.

---

## Setup & Launch Instructions

### 1. Activate Virtual Environment
From the project root (`Flight_Fare_Prediction`):

**Windows (PowerShell):**
```powershell
.\.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies *(if setting up a fresh environment)*
```powershell
pip install -r requirements.txt
```

### 3. Launch the Interactive Web Application
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```
Open the local URL displayed in the terminal (default: `http://localhost:8501`).

### 4. Optional Standalone Module Commands
- **Run prediction pipeline smoke check:**
  ```powershell
  .\.venv\Scripts\python.exe -m src.prediction
  ```
- **Re-run data preprocessing (`data/processed/`):**
  ```powershell
  .\.venv\Scripts\python.exe src\data_preprocessing.py
  ```
- **Re-run model benchmarking & training (`models/`):**
  ```powershell
  .\.venv\Scripts\python.exe src\model_training.py
  ```
