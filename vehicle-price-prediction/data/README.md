# Sri Lankan Used Vehicle Prices Dataset — Data Card

## Overview
- **File:** [`car_price_dataset.csv`](car_price_dataset.csv)
- **Published Repository Location:** [GitHub Dataset Folder](https://github.com/Ifath-101/Pre-owned-Vehicle-Price-Prediction/tree/master/vehicle-price-prediction/data) | [Direct CSV Link](https://github.com/Ifath-101/Pre-owned-Vehicle-Price-Prediction/blob/master/vehicle-price-prediction/data/car_price_dataset.csv)
- **Source:** Sri Lankan online vehicle marketplace classifieds compiled for academic machine learning research (`Date` range: `2024-12-03` to `2025-02-05`, spanning `107` Sri Lankan towns/cities).
- **Records:** `12,500` rows × `17` columns (`0` missing values).
- **Target Variable:** `Price` (in **Lakhs LKR**, where `1 Lakh = LKR 100,000`).

---

## Column Descriptions

| Column | Type | Description | Observed Range / Distribution |
|---|---|---|---|
| `Unnamed: 0` | Integer | Original CSV row index (`0` to `12499`); excluded during modeling | `0 – 12,499` |
| `Brand` | Categorical | Vehicle manufacturer (`50` unique brands) | Top: `TOYOTA` (`3,732`), `SUZUKI` (`2,988`), `NISSAN` (`1,477`), `HONDA` (`975`) |
| `Model` | Categorical | Vehicle model/trim string (`1,616` unique values) | Top: `ALTO` (`436`), `VITZ` (`418`), `WAGON R STINGRAY` (`335`), `MARUTI` (`229`) |
| `YOM` | Integer | Year of manufacture | `1956 – 2024` (median: `2013`) |
| `Engine (cc)` | Float | Engine displacement in cubic centimetres (`0.0` for EVs) | `0.0 – 4,800.0` (median: `1,300.0`) |
| `Gear` | Categorical | Transmission type (`2` categories) | `Automatic` (`8,963`), `Manual` (`3,537`) |
| `Fuel Type` | Categorical | Fuel / powertrain type (`4` categories) | `Petrol` (`9,142`), `Hybrid` (`2,438`), `Diesel` (`665`), `Electric` (`255`) |
| `Millage(KM)` | Float | Odometer reading in kilometres | `11,000 – 759,000` (median: `132,000`) |
| `Town` | Categorical | Vehicle location (`107` Sri Lankan towns/districts) | Top: `Colombo` (`1,304`), `Kurunegala` (`843`), `Gampaha` (`821`), `Kandy` (`819`) |
| `Date` | Date (String) | Listing date (`YYYY-MM-DD`, `65` unique dates) | `2024-12-03` to `2025-02-05` |
| `Leasing` | Categorical | Whether an ongoing lease is attached | `No Leasing` (`11,954`), `Ongoing Lease` (`546`) |
| `Condition` | Categorical | Advertised vehicle condition | `USED` (`12,176`), `NEW` (`324`) |
| `AIR CONDITION` | Categorical | Air conditioning availability | `Available` (`12,290`), `Not_Available` (`210`) |
| `POWER STEERING` | Categorical | Power steering availability | `Available` (`11,613`), `Not_Available` (`887`) |
| `POWER MIRROR` | Categorical | Power mirror availability | `Available` (`9,935`), `Not_Available` (`2,565`) |
| `POWER WINDOW` | Categorical | Power window availability | `Available` (`10,674`), `Not_Available` (`1,826`) |
| `Price` | Float | **Target:** Advertised selling price in **Lakhs LKR** | `2.65 – 790.00` Lakhs (median: `56.69` Lakhs) |

---

## Known Limitations
1. **Brand Concentration:** The top 4 Japanese brands (`TOYOTA`, `SUZUKI`, `NISSAN`, `HONDA`) account for `73.4%` (`9,172 / 12,500`) of listings, while `14` brands have fewer than `10` rows—creating higher prediction variance on rare/luxury brands.
2. **Asking Prices vs. Final Sale Prices:** Values in `Price` reflect seller asking prices rather than verified transaction prices, and the dataset includes high-value outliers up to `790.0` Lakhs (`LKR 79,000,000`).
3. **Narrow Time Window:** Listings span only `2024-12-03` to `2025-02-05`, so macro price shifts caused by exchange-rate or import-policy changes outside that window are not captured.
4. **Mixed Condition & Vintage Rows:** Although primarily used vehicles (`12,176` `USED`), `324` `NEW` listings and vintage cars back to `1956` are present.
5. **Unobserved Vehicle History & Duplicates:** Factors such as accident history, interior/body condition, service records, and number of previous owners are not recorded; additionally, `18` duplicate vehicle rows exist when ignoring `Unnamed: 0`.
6. **Zero Engine Displacement for EVs & High Model Cardinality:** Electric vehicles appear with `Engine (cc) = 0.0`, and free-form trim strings yield `1,616` unique `Model` labels.
