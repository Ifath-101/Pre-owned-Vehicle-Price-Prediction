"""
collect.py - Sri Lankan Used Vehicle Data Collector

Collects real vehicle advertisement records from permitted Sri Lankan
marketplace sources (currently buyme.lk) using Requests and BeautifulSoup,
and supports importing authorized CSV exports for restricted sources
(such as ikman.lk, riyasewana.com, or patpat.lk).

Key features:
- Checks robots.txt before collecting.
- Uses polite request delays and a clear User-Agent.
- Resumable: skips listing URLs already present in data/raw_vehicle_data.csv.
- Privacy-safe: never stores seller names, phone numbers, emails, or addresses.
- No fabrication: missing fields are left blank (empty) rather than guessed.
"""

import argparse
import csv
import json
import os
import re
import time
from pathlib import Path
from urllib.parse import urljoin
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

# Project paths (resolved relative to this script so it runs cleanly from anywhere)
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
IMPORTS_DIR = DATA_DIR / "imports"
RAW_CSV_PATH = DATA_DIR / "raw_vehicle_data.csv"

# Polite HTTP settings
USER_AGENT = "SriLankaAcademicMLProject/1.0 (University ML Coursework; non-commercial)"
REQUEST_TIMEOUT = 20
REQUEST_DELAY_SECONDS = 0.6  # Polite pause between individual requests

# Columns saved in raw_vehicle_data.csv (no personal/seller information)
RAW_COLUMNS = [
    "brand",
    "model",
    "year",
    "mileage_km",
    "transmission",
    "fuel_type",
    "engine_cc",
    "vehicle_type",
    "district",
    "price_lkr",
    "listing_url",
    "source",
    "listing_status",
    "ad_title",
]

# Keywords indicating a listing is NOT a registered used vehicle sale
TITLE_UNREGISTERED_OR_NEW_PATTERN = re.compile(
    r"\b(unregistered|un-registered|not\s+registered|brand\s*new|brandnew|"
    r"reconditioned|recondition|zero\s+mileage|0\s*km|permit\s+vehicle)\b",
    re.IGNORECASE,
)
DESC_UNREGISTERED_OR_NEW_PATTERN = re.compile(
    r"\b(unregistered|un-registered|not\s+registered|auction\s+grade|"
    r"zero\s+mileage|permit\s+vehicle)\b|"
    r"condition\s*[:\-]\s*(?:unregistered|brand\s*new|reconditioned?)",
    re.IGNORECASE,
)
NON_SALE_PATTERN = re.compile(
    r"\b(rent\s*a\s*car|for\s+rent|for\s+hire|wedding\s+hire|spare\s+parts|"
    r"vehicle\s+parts|wanted\s+to\s+buy|looking\s+to\s+buy)\b",
    re.IGNORECASE,
)
PHONE_SCRUB_PATTERN = re.compile(r"(?:\+?94|0)?\s*\d[\d\s\-]{7,12}\d")

# Column aliases for authorized CSV imports (e.g., manual exports from ikman/riyasewana)
IMPORT_COLUMN_ALIASES = {
    "brand": ["brand", "make", "manufacturer"],
    "model": ["model", "vehicle_model"],
    "year": ["year", "model_year", "manufacture_year", "yom"],
    "mileage_km": ["mileage_km", "mileage", "km", "odometer"],
    "transmission": ["transmission", "gear", "gearbox"],
    "fuel_type": ["fuel_type", "fuel"],
    "engine_cc": ["engine_cc", "engine_capacity", "capacity", "cc", "engine"],
    "vehicle_type": ["vehicle_type", "body_type", "type", "category"],
    "district": ["district", "location", "city", "area"],
    "price_lkr": ["price_lkr", "price", "price_rs", "amount"],
    "listing_url": ["listing_url", "url", "ad_url", "link"],
    "source": ["source", "website", "platform"],
    "listing_status": ["listing_status", "condition", "status"],
    "ad_title": ["ad_title", "title", "heading"],
}


def ensure_directories() -> None:
    """Create data and imports directories if they do not exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    IMPORTS_DIR.mkdir(parents=True, exist_ok=True)


def load_existing_urls(csv_path: Path) -> set[str]:
    """Load already-collected listing URLs so collection can resume safely."""
    seen_urls: set[str] = set()
    if not csv_path.exists():
        return seen_urls

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            url = (row.get("listing_url") or "").strip()
            if url:
                seen_urls.add(url)
    return seen_urls


def append_records(csv_path: Path, records: list[dict]) -> None:
    """Append extracted records to raw_vehicle_data.csv, writing header if new."""
    if not records:
        return

    file_exists = csv_path.exists() and csv_path.stat().st_size > 0
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RAW_COLUMNS)
        if not file_exists:
            writer.writeheader()
        for rec in records:
            clean_rec = {col: rec.get(col, "") for col in RAW_COLUMNS}
            writer.writerow(clean_rec)


def check_robots_txt(base_url: str, sample_paths: list[str], session: requests.Session) -> bool:
    """Fetch and verify robots.txt allows our User-Agent to read target paths."""
    robots_url = urljoin(base_url, "/robots.txt")
    try:
        resp = session.get(robots_url, timeout=REQUEST_TIMEOUT)
        if resp.status_code != 200:
            print(f"[robots] Could not fetch {robots_url} (HTTP {resp.status_code}); skipping source.")
            return False

        parser = RobotFileParser()
        parser.parse(resp.text.splitlines())

        # Respect explicit AI-training opt-out signals if present
        if "ai-train=no" in resp.text.lower():
            print(f"[robots] {base_url} specifies ai-train=no; skipping source.")
            return False

        for path in sample_paths:
            full_url = urljoin(base_url, path)
            if not parser.can_fetch(USER_AGENT, full_url):
                print(f"[robots] Disallowed by robots.txt: {full_url}")
                return False
        return True
    except requests.RequestException as exc:
        print(f"[robots] Error checking {robots_url}: {exc}")
        return False


def scrub_title(title: str) -> str:
    """Remove any accidental phone-number-like digit sequences from an ad title."""
    if not title:
        return ""
    cleaned = PHONE_SCRUB_PATTERN.sub("", title)
    return re.sub(r"\s+", " ", cleaned).strip()


def classify_listing_status(ad_type: str, title: str, slug: str, description: str) -> str:
    """
    Determine whether an ad is a registered used vehicle for sale,
    unregistered/brand-new, or non-sale (rental/parts/wanted).
    Avoids false positives from phrases like 'brand new tyres' in descriptions.
    """
    if ad_type and ad_type.lower() != "for_sale":
        return "non_sale_or_rental"

    title_and_slug = f"{title} {slug.replace('-', ' ')}"
    combined_text = f"{title_and_slug} {description}"
    if NON_SALE_PATTERN.search(combined_text):
        return "non_sale_or_rental"

    # Ignore 'brand new condition' in title, which sellers use for used cars
    title_check = re.sub(r"\bbrand\s*new\s+condition\b", "", title_and_slug, flags=re.IGNORECASE)
    if TITLE_UNREGISTERED_OR_NEW_PATTERN.search(title_check):
        return "unregistered_or_new"

    if DESC_UNREGISTERED_OR_NEW_PATTERN.search(description):
        return "unregistered_or_new"

    return "registered_used"


KNOWN_BRANDS = sorted(
    [
        "Mercedes-Benz", "Mercedes Benz", "Land Rover", "Range Rover", "Maruti Suzuki",
        "Toyota", "Toyoto", "Honda", "Suzuki", "Nissan", "Mitsubishi", "Daihatsu",
        "Diahatsu", "Mazda", "Subaru", "Hyundai", "Kia", "Micro", "Perodua", "Tata",
        "Mahindra", "DFSK", "BAIC", "Beijing", "BYD", "Chery", "Zotye", "MG", "BMW",
        "Benz", "Audi", "Volkswagen", "VW", "Volvo", "Peugeot", "Renault", "Chevrolet",
        "Ford", "Isuzu", "SsangYong", "Lexus", "Mini", "Porsche", "Fiat", "Daewoo",
        "Proton", "Geely", "Tesla", "Jeep", "Maruti", "Jaguar", "Skoda", "Citroen",
        "Opel", "Austin", "Morris", "Bajaj", "JAC", "Foton",
    ],
    key=len,
    reverse=True,
)


def extract_labeled_field(description: str, labels: list[str]) -> str:
    """
    Extract an explicitly labeled value (e.g., '• Engine Capacity: 1,500cc')
    from the ad's own structured description lines if missing from attributes.
    """
    if not description:
        return ""
    label_group = "|".join(re.escape(lbl) for lbl in labels)
    pattern = re.compile(
        rf"(?:^|\r?\n)[^\w\r\n]*(?:{label_group})\s*[:\-–]\s*([^\r\n]+)",
        re.IGNORECASE,
    )
    match = pattern.search(description)
    return match.group(1).strip() if match else ""


def extract_brand_model_year_from_title(title: str) -> tuple[str, str, str]:
    """
    Extract brand, model, and year when explicitly written in the ad title
    (e.g., 'Toyota Vitz KSP 90 2007' or 'MITSUBISHI MONTERO 2013 FOR SALE').
    Returns empty strings for any part not explicitly present.
    """
    if not title:
        return "", "", ""

    clean_t = re.sub(r"\s+", " ", title).strip()
    year_match = re.search(r"\b(19[5-9]\d|20[0-2]\d)\b", clean_t)
    year_val = year_match.group(1) if year_match else ""

    # Strip leading year if title starts with year (e.g., '2007 TOYOTA AXIO')
    work = re.sub(r"^(?:19[5-9]\d|20[0-2]\d)\b[\s\-–]*", "", clean_t).strip()

    brand_val = ""
    for b in KNOWN_BRANDS:
        m = re.match(rf"^{re.escape(b)}\b[\s\-–]*(.*)$", work, re.IGNORECASE)
        if m:
            brand_val = b
            work = m.group(1).strip()
            break

    model_val = ""
    if brand_val and work:
        # Remove trailing year, 'for sale', location suffixes, or extra promo words
        work = re.split(
            r"\b(?:for\s+sale|in\s+[A-Za-z]+|urgent|mint\s+condition|good\s+condition)\b",
            work,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        work = re.sub(r"\b(?:19[5-9]\d|20[0-2]\d)(?:/(?:19[5-9]\d|20[0-2]\d))?\b", "", work)
        work = re.sub(r"[\-–|/]+$", "", work).strip(" ,.-–|/")
        model_val = re.sub(r"\s+", " ", work).strip()

    return brand_val, model_val, year_val


def parse_buyme_listing(html_text: str, url: str) -> dict | None:
    """Parse a single BuyMe.lk classified ad page using BeautifulSoup."""
    soup = BeautifulSoup(html_text, "html.parser")
    app_div = soup.find(attrs={"data-page": True})
    if not app_div:
        return None

    try:
        page_data = json.loads(app_div["data-page"])
    except (json.JSONDecodeError, TypeError):
        return None

    ad = page_data.get("props", {}).get("ad")
    if not isinstance(ad, dict):
        return None

    # Only keep currency LKR (or empty currency assumed LKR on local site)
    currency = (ad.get("currency") or "LKR").strip().upper()
    if currency not in ("LKR", "RS", ""):
        return None

    attributes = ad.get("attributes") if isinstance(ad.get("attributes"), dict) else {}
    card_facts = ad.get("card_facts") if isinstance(ad.get("card_facts"), dict) else {}
    description = ad.get("description") or ""
    raw_title = ad.get("title") or ""
    slug = ad.get("slug") or ""
    ad_type = ad.get("ad_type") or ""

    # Read vehicle attributes directly from source fields (never fabricate missing ones)
    brand = str(attributes.get("brand") or extract_labeled_field(description, ["Brand", "Make"]) or "").strip()
    model = str(attributes.get("model") or extract_labeled_field(description, ["Model"]) or "").strip()
    year = str(
        attributes.get("year")
        or card_facts.get("year")
        or extract_labeled_field(description, ["Year of Manufacture", "Model Year", "Manufacture Year", "Year", "YOM"])
        or ""
    ).strip()

    # If brand is empty but model starts with a known brand (e.g., 'Tata Nano Twist XM')
    if not brand and model:
        for b in KNOWN_BRANDS:
            m = re.match(rf"^{re.escape(b)}\b[\s\-–]+(.+)$", model, re.IGNORECASE)
            if m:
                brand = b
                model = m.group(1).strip()
                break

    # Fall back to explicit brand/model/year stated in the ad title
    if not brand or not model or not year:
        t_brand, t_model, t_year = extract_brand_model_year_from_title(raw_title)
        if not brand and t_brand:
            brand = t_brand
        if not model and t_model:
            model = t_model
        if not year and t_year:
            year = t_year

    mileage = str(
        attributes.get("mileage")
        or card_facts.get("mileage")
        or extract_labeled_field(description, ["Mileage", "Odometer"])
        or ""
    ).strip()
    if not mileage:
        km_match = re.search(r"\b(\d{1,3}(?:,\d{3})+|\d{4,6})\s*km(?!\s*/\s*l)\b", description, re.IGNORECASE)
        if km_match:
            mileage = km_match.group(1)

    transmission = str(
        attributes.get("transmission")
        or card_facts.get("transmission")
        or extract_labeled_field(description, ["Transmission", "Gear"])
        or ""
    ).strip()
    if not transmission:
        tr_match = re.search(r"\b(Automatic|Manual|Tiptronic|CVT)\b", f"{raw_title} {description}", re.IGNORECASE)
        if tr_match:
            transmission = tr_match.group(1)

    desc_fuel = extract_labeled_field(description, ["Fuel Type", "Fuel"])
    fuel_type = str(
        attributes.get("fuel_type")
        or card_facts.get("fuel_type")
        or desc_fuel
        or ""
    ).strip()
    if "hybrid" in desc_fuel.lower() and "hybrid" not in fuel_type.lower():
        fuel_type = desc_fuel
    if not fuel_type:
        # Match explicit EV phrases only (avoid 'electric seats/mirrors/tailgate')
        ft_match = re.search(
            r"\b(Petrol\s+Hybrid|Plug-?in\s+Hybrid|Hybrid|Petrol|Diesel|Electric\s+(?:Vehicle|Car|Drive)|100%\s*Electric)\b",
            f"{raw_title} {description}",
            re.IGNORECASE,
        )
        if ft_match:
            matched_ft = ft_match.group(1)
            fuel_type = "Electric" if "electric" in matched_ft.lower() else matched_ft

    engine_cc = str(
        attributes.get("engine_cc")
        or extract_labeled_field(description, ["Engine Capacity", "Engine", "Capacity"])
        or ""
    ).strip()
    if not engine_cc:
        cc_match = re.search(r"\b(\d(?:,\d{3}|\d{2,3}))\s*cc\b", f"{raw_title} {description}", re.IGNORECASE)
        if cc_match:
            engine_cc = cc_match.group(1)

    body_type = str(
        attributes.get("body_type")
        or extract_labeled_field(description, ["Body Type", "Vehicle Type", "Body"])
        or ""
    ).strip()

    # Fallback vehicle_type from leaf category if it explicitly says Vans
    if not body_type:
        leaf = (ad.get("category_leaf_name") or ad.get("category") or "").strip()
        if leaf.lower() in ("vans", "van"):
            body_type = "Van"

    location = str(ad.get("location") or ad.get("location_raw") or "").strip()
    price = ad.get("price")
    price_str = "" if price is None or ad.get("is_free") else str(price).strip()

    status = classify_listing_status(ad_type, raw_title, slug, description)

    # Note: we intentionally DO NOT store seller_name, seller_phone, seller_email, or description
    return {
        "brand": brand,
        "model": model,
        "year": year,
        "mileage_km": mileage,
        "transmission": transmission,
        "fuel_type": fuel_type,
        "engine_cc": engine_cc,
        "vehicle_type": body_type,
        "district": location,
        "price_lkr": price_str,
        "listing_url": url,
        "source": "buyme.lk",
        "listing_status": status,
        "ad_title": scrub_title(raw_title),
    }


def discover_buyme_urls(session: requests.Session, max_pages_per_category: int = 40) -> list[str]:
    """Paginate through BuyMe.lk Cars and Vans search pages to gather ad URLs."""
    base_url = "https://buyme.lk"
    categories = ["/search/cars", "/search/vans"]
    discovered: list[str] = []
    seen_in_run: set[str] = set()

    ad_url_pattern = re.compile(r"^https://buyme\.lk/srs/classified-ads/[a-zA-Z0-9_-]+$")

    for category_path in categories:
        print(f"[discover] Scanning {base_url}{category_path} ...")
        for page in range(1, max_pages_per_category + 1):
            page_url = f"{base_url}{category_path}?page={page}"
            try:
                resp = session.get(page_url, timeout=REQUEST_TIMEOUT)
            except requests.RequestException as exc:
                print(f"[discover] Network error on {page_url}: {exc}")
                break

            if resp.status_code in (403, 429):
                print(f"[discover] Access restricted (HTTP {resp.status_code}) on {page_url}. Stopping politely.")
                return discovered
            if resp.status_code != 200:
                print(f"[discover] HTTP {resp.status_code} on {page_url}; stopping category.")
                break

            soup = BeautifulSoup(resp.text, "html.parser")
            page_links: list[str] = []
            for a_tag in soup.find_all("a", href=True):
                href = urljoin(base_url, a_tag["href"].split("?")[0].rstrip("/"))
                if ad_url_pattern.match(href) and href not in seen_in_run:
                    seen_in_run.add(href)
                    page_links.append(href)

            # Stop when a page returns no new ads
            if not page_links:
                print(f"[discover] No new listings on page {page}; finished {category_path}.")
                break

            discovered.extend(page_links)
            print(f"[discover]   Page {page}: found {len(page_links)} ads (total discovered: {len(discovered)})")
            time.sleep(REQUEST_DELAY_SECONDS)

    return discovered


def collect_from_buyme(max_records: int | None = None) -> int:
    """Collect vehicle ads from BuyMe.lk with resumability and polite delays."""
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    if not check_robots_txt("https://buyme.lk", ["/search/cars", "/search/vans", "/srs/classified-ads/sample"], session):
        print("[buyme.lk] Collection skipped due to robots.txt restriction.")
        return 0

    existing_urls = load_existing_urls(RAW_CSV_PATH)
    print(f"[resume] Found {len(existing_urls)} previously collected URLs in {RAW_CSV_PATH.name}.")

    all_urls = discover_buyme_urls(session)
    pending_urls = [u for u in all_urls if u not in existing_urls]
    print(f"[collect] {len(pending_urls)} new listings to fetch (skipping {len(all_urls) - len(pending_urls)} already saved).")

    if max_records is not None:
        pending_urls = pending_urls[:max_records]

    batch: list[dict] = []
    total_saved = 0

    for idx, url in enumerate(pending_urls, start=1):
        try:
            resp = session.get(url, timeout=REQUEST_TIMEOUT)
            if resp.status_code in (403, 429):
                print(f"[collect] Received HTTP {resp.status_code}; stopping politely and saving progress.")
                break
            if resp.status_code != 200:
                print(f"[collect] Skipping {url} (HTTP {resp.status_code})")
                time.sleep(REQUEST_DELAY_SECONDS)
                continue

            record = parse_buyme_listing(resp.text, url)
            if record:
                batch.append(record)
                existing_urls.add(url)
                total_saved += 1
        except requests.RequestException as exc:
            print(f"[collect] Error fetching {url}: {exc}")

        # Flush every 25 records so progress is preserved if interrupted
        if len(batch) >= 25:
            append_records(RAW_CSV_PATH, batch)
            print(f"[collect] Progress: {idx}/{len(pending_urls)} processed, saved {total_saved} new records.")
            batch.clear()

        time.sleep(REQUEST_DELAY_SECONDS)

    if batch:
        append_records(RAW_CSV_PATH, batch)

    print(f"[buyme.lk] Finished. Newly saved records: {total_saved}")
    return total_saved


def _find_alias_value(normalized_row: dict[str, str], target_col: str) -> str:
    """Look up a column value from an imported CSV using known header aliases."""
    for alias in IMPORT_COLUMN_ALIASES.get(target_col, [target_col]):
        if alias in normalized_row and normalized_row[alias] != "":
            return normalized_row[alias]
    return ""


def import_authorized_csv(csv_file: Path, default_source: str = "authorized_csv_import") -> int:
    """
    Import vehicle listings from an authorized external CSV file (for example,
    data obtained with written permission from ikman.lk, riyasewana.com, or patpat.lk).
    Drops any PII columns and deduplicates by listing_url against raw_vehicle_data.csv.
    """
    if not csv_file.exists():
        print(f"[import] File not found: {csv_file}")
        return 0

    existing_urls = load_existing_urls(RAW_CSV_PATH)
    imported_records: list[dict] = []

    with csv_file.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row_num, raw_row in enumerate(reader, start=1):
            # Normalize keys to lowercase snake_case so flexible headers work
            norm_row = {
                re.sub(r"[^a-z0-9]+", "_", k.strip().lower()).strip("_"): (v or "").strip()
                for k, v in raw_row.items()
                if k is not None
            }

            url = _find_alias_value(norm_row, "listing_url")
            if not url:
                url = f"import://{csv_file.name}#row-{row_num}"
            if url in existing_urls:
                continue

            title = scrub_title(_find_alias_value(norm_row, "ad_title"))
            status_raw = _find_alias_value(norm_row, "listing_status")
            status = classify_listing_status("for_sale", f"{title} {status_raw}", "", "")

            rec = {
                "brand": _find_alias_value(norm_row, "brand"),
                "model": _find_alias_value(norm_row, "model"),
                "year": _find_alias_value(norm_row, "year"),
                "mileage_km": _find_alias_value(norm_row, "mileage_km"),
                "transmission": _find_alias_value(norm_row, "transmission"),
                "fuel_type": _find_alias_value(norm_row, "fuel_type"),
                "engine_cc": _find_alias_value(norm_row, "engine_cc"),
                "vehicle_type": _find_alias_value(norm_row, "vehicle_type"),
                "district": _find_alias_value(norm_row, "district"),
                "price_lkr": _find_alias_value(norm_row, "price_lkr"),
                "listing_url": url,
                "source": _find_alias_value(norm_row, "source") or default_source,
                "listing_status": status,
                "ad_title": title,
            }
            imported_records.append(rec)
            existing_urls.add(url)

    append_records(RAW_CSV_PATH, imported_records)
    print(f"[import] Imported {len(imported_records)} new records from {csv_file.name}.")
    return len(imported_records)


def import_all_from_folder() -> int:
    """Import any CSV files placed inside data/imports/."""
    total = 0
    for csv_path in sorted(IMPORTS_DIR.glob("*.csv")):
        total += import_authorized_csv(csv_path, default_source=csv_path.stem)
    return total


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect real Sri Lankan used vehicle listings into data/raw_vehicle_data.csv."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of new listings to fetch in this run.",
    )
    parser.add_argument(
        "--import-csv",
        type=Path,
        default=None,
        help="Path to an authorized CSV export to import (for ikman/riyasewana/etc.).",
    )
    parser.add_argument(
        "--import-only",
        action="store_true",
        help="Only run CSV import without scraping online sources.",
    )
    args = parser.parse_args()

    ensure_directories()

    if args.import_csv is not None:
        import_authorized_csv(args.import_csv)

    # Also pick up any CSVs dropped into data/imports/
    import_all_from_folder()

    if not args.import_only:
        collect_from_buyme(max_records=args.limit)


if __name__ == "__main__":
    main()
