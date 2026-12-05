# Sri Lankan Used Vehicle Price Prediction

Machine Learning project for predicting Sri Lankan used vehicle prices using `data/car_price_dataset.csv`, a trained CatBoost regression model (`models/vehicle_price_model.cbm`), and an interactive Streamlit web frontend (`app.py`).

## 1. Project Structure

```text
Final_Project/
├── .gitignore
├── README.md
└── vehicle-price-prediction/
    ├── .venv/                          # Python 3.11 virtual environment
    ├── data/
    │   ├── car_price_dataset.csv       # Dataset (12,500 rows, 17 columns)
    │   └── README.md                   # Dataset Data Card
    ├── models/
    │   ├── vehicle_price_model.cbm     # Trained CatBoostRegressor model
    │   └── feature_importance.csv      # Model feature importances
    ├── notebooks/
    │   └── Work.ipynb                  # EDA, training, and evaluation notebook
    ├── app.py                          # Streamlit multipage entry point & Price Predictor
    ├── insights_page.py                # Model Evaluation, SHAP & Features page
    ├── shared.py                       # Shared model/data loaders, styling & SHAP helpers
    └── requirements.txt
```

## 2. Published Dataset & Trained Model

- **Published Dataset (GitHub):**
  - **Data Card & Folder:** https://github.com/Ifath-101/Pre-owned-Vehicle-Price-Prediction/tree/master/vehicle-price-prediction/data
  - **Direct CSV (`car_price_dataset.csv`):** https://github.com/Ifath-101/Pre-owned-Vehicle-Price-Prediction/blob/master/vehicle-price-prediction/data/car_price_dataset.csv
- **Dataset Summary:** `12,500` listings (`17` columns, `0` missing values; `50` brands, `1,616` models), target `Price` in Lakhs LKR (`2.65`–`790.0` Lakhs, median `56.69` Lakhs; `1 Lakh = 100,000 LKR`). See [vehicle-price-prediction/data/README.md](vehicle-price-prediction/data/README.md) for the full Data Card.
- **Model (`models/vehicle_price_model.cbm`):** Trained `CatBoostRegressor` (`iterations=1000`, `depth=5`, `learning_rate=0.1`, Test `R² = 0.8782`, Test `MAE = 7.52 Lakhs`, Test `RMSE = 20.88 Lakhs`) using 13 features:
  `Brand`, `Model`, `Engine (cc)`, `Gear`, `Fuel Type`, `Millage(KM)`, `Leasing`, `Condition`, `AIR CONDITION`, `POWER STEERING`, `POWER MIRROR`, `POWER WINDOW`, and `Vehicle_Age` (`Date.year - YOM`).

## 3. Virtual Environment Setup & Activation

### Activate in PowerShell (from `Final_Project/`)
```powershell
.\vehicle-price-prediction\.venv\Scripts\Activate.ps1
```

### Activate in PowerShell (from `vehicle-price-prediction/`)
```powershell
.\.venv\Scripts\Activate.ps1
```

### Activate in Command Prompt (`cmd.exe`)
```cmd
vehicle-price-prediction\.venv\Scripts\activate.bat
```

*(If PowerShell blocks script activation, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or run Python directly via `.\vehicle-price-prediction\.venv\Scripts\python.exe`.)*

If setting up from scratch on another machine:
```powershell
pip install -r requirements.txt
```

## 4. Running the Price Prediction Web App

From `Final_Project/`:
```powershell
.\vehicle-price-prediction\.venv\Scripts\streamlit.exe run vehicle-price-prediction\app.py
```

Or from `vehicle-price-prediction/` (with `.venv` activated):
```powershell
streamlit run app.py
```

Then open the local URL shown in the terminal (by default `http://localhost:8501`) and use the top navigation bar to switch between:
- **Price Predictor:** Enter vehicle specifications to estimate market value (`Lakhs`, `LKR`, `Millions`) along with a per-vehicle TreeSHAP explanation.
- **Model Evaluation & SHAP:** View evaluation metrics, TreeSHAP global & distribution plots, actual-vs-predicted & residual charts, brand-level accuracy, feature schema, and CatBoost hyperparameters.
