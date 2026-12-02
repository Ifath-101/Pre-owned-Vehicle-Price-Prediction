# Sri Lankan Used Vehicle Price Prediction

Machine Learning project for predicting Sri Lankan used vehicle prices using `data/car_price_dataset.csv`.

## 1. Project Structure

```text
vehicle-price-prediction/
├── .venv/                      # Python 3.11 virtual environment (with Jupyter kernel)
├── data/
│   └── car_price_dataset.csv   # Dataset (9,788 rows, 17 columns)
├── notebooks/                  # Jupyter notebooks for EDA and modeling
├── requirements.txt
└── README.md
```

## 2. Dataset Overview (`data/car_price_dataset.csv`)

- **Rows:** 9,788
- **Columns (17):**
  `Unnamed: 0`, `Brand`, `Model`, `YOM`, `Engine (cc)`, `Gear`, `Fuel Type`, `Millage(KM)`, `Town`, `Date`, `Leasing`, `Condition`, `AIR CONDITION`, `POWER STEERING`, `POWER MIRROR`, `POWER WINDOW`, `Price`
- **Target variable:** `Price`

## 3. Virtual Environment Setup & Activation

The `.venv` virtual environment is already created in `vehicle-price-prediction/.venv` with `pandas`, `numpy`, `matplotlib`, `ipykernel`, `nbclient`, `requests`, and `beautifulsoup4` installed.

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

## 4. Running Jupyter Notebooks in the IDE

1. Open or create a `.ipynb` file inside `notebooks/`.
2. Click **Select Kernel** (top-right) → **Python Environments...** → choose **`Python 3.11 (.venv)`** (`vehicle-price-prediction\.venv\Scripts\python.exe`).
3. To install additional ML libraries (such as `scikit-learn` or `seaborn`) after activating `.venv`:
   ```powershell
   pip install scikit-learn seaborn
   ```
