# Sri Lankan Used Vehicle Price Prediction — Data Collection Pipeline

Simple, compliant Python data collection and cleaning pipeline for gathering real Sri Lankan used vehicle advertisements into an ML-ready CSV dataset.

## 1. Website Policy & Access Audit

Before automating any collection, each Sri Lankan marketplace was inspected (`robots.txt`, Terms & Conditions, and HTTP access controls):

| Website | Policy / Technical Findings | Automation Status |
|---|---|---|
| **buyme.lk** | `robots.txt` allows `/` (only disallows account/admin/checkout routes). Terms contain no anti-scraping prohibition, and public classified pages load cleanly without CAPTCHA or Cloudflare blocks. | **Automated** (Cars & Vans categories) |
| **ikman.lk** | Scraping prohibited without written permission (and Terms forbid automated harvesting). | **Not automated** — CSV import supported |
| **riyasewana.com** | Protected by Cloudflare (`HTTP 403 Forbidden` on automated requests). | **Not automated** — CSV import supported |
| **patpat.lk** | Protected by Cloudflare (`HTTP 403 Forbidden` on automated requests). | **Not automated** — CSV import supported |
| **hitad.lk / motorbay.lk** | `robots.txt` explicitly sets `Content-Signal: ai-train=no`. | **Excluded** |
| **motorco.lk / aduwata.lk / careka.lk** | Terms explicitly prohibit scraping, automated access, or reproducing content without written consent. | **Excluded** |
| **autolanka.com** | `robots.txt` disallows `/*listing-details.html*` and Terms restrict license to personal shopping (~50 listings total). | **Excluded** |
| **pricelanka.lk** | Indexes brand-new vehicle prices rather than registered used vehicles. | **Excluded** |

No CAPTCHAs, login walls, rate limits, or anti-bot protections are bypassed anywhere in this project.

## 2. Project Structure

```text
vehicle-price-prediction/
├── data/
│   ├── imports/                  # Drop authorized external CSVs here
│   ├── raw_vehicle_data.csv      # Raw extracted records (no seller PII)
│   ├── cleaned_vehicle_data.csv  # Cleaned ML-ready dataset
│   └── collection_summary.txt    # Counts, missing values, sources, outliers
├── scraper/
│   ├── collect.py                # Resumable collector + CSV import fallback
│   └── clean.py                  # Data cleaning & summary generator
├── requirements.txt
└── README.md
```

## 3. Setup (Virtual Environment)

```powershell
cd vehicle-price-prediction
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 4. Running Collection & Cleaning

### Collect live permitted ads (resumable)
```powershell
.venv\Scripts\python.exe scraper\collect.py
```
- Safe to re-run later: URLs already in `data/raw_vehicle_data.csv` are skipped automatically.
- Optional `--limit 50` fetches at most 50 new records in one run.

### Clean the dataset
```powershell
.venv\Scripts\python.exe scraper\clean.py
```
This produces `data/cleaned_vehicle_data.csv` and `data/collection_summary.txt`.

## 5. Using the Authorized CSV Import Fallback

If you obtain written permission or an authorized CSV export from another source (e.g., `ikman.lk`, `riyasewana.com`, or `patpat.lk`):

1. Place the CSV file inside `data/imports/` (or pass its path via `--import-csv`).
   Accepted column names (flexible aliases) include: `brand` (`make`), `model`, `year` (`yom`), `mileage_km` (`mileage`), `transmission`, `fuel_type`, `engine_cc` (`capacity`), `vehicle_type` (`body_type`), `district` (`location`), `price_lkr` (`price`), `listing_url` (`url`), `source`.
2. Run:
   ```powershell
   .venv\Scripts\python.exe scraper\collect.py --import-csv path\to\authorized_export.csv --import-only
   .venv\Scripts\python.exe scraper\clean.py
   ```
Any personal seller columns (`seller_name`, phone numbers, emails, addresses) are ignored and never written to disk, and duplicate URLs are automatically skipped.
