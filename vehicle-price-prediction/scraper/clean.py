"""
clean.py - Sri Lankan Used Vehicle Data Cleaner

Reads data/raw_vehicle_data.csv, cleans and standardizes fields, removes
duplicates, non-registered/non-sale listings, and invalid records, identifies
extreme price outliers for manual inspection, and outputs:
- data/cleaned_vehicle_data.csv
- data/collection_summary.txt

No missing values are fabricated or imputed with synthetic data.
"""

import re
from datetime import datetime
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_CSV_PATH = DATA_DIR / "raw_vehicle_data.csv"
CLEANED_CSV_PATH = DATA_DIR / "cleaned_vehicle_data.csv"
SUMMARY_TXT_PATH = DATA_DIR / "collection_summary.txt"

FINAL_COLUMNS = [
    "brand",
    "model",
    "year",
    "mileage_km",
    "transmission",
    "fuel_type",
    "engine_cc",
    "price_lkr",
]

CURRENT_YEAR = datetime.now().year
MIN_VALID_YEAR = 1950
MAX_VALID_YEAR = CURRENT_YEAR + 1
MIN_VALID_PRICE_LKR = 100_000  # Filters obvious placeholders (e.g., Rs. 1 / Rs. 12) or monthly lease figures
MAX_VALID_MILEAGE_KM = 1_500_000

UNREGISTERED_OR_NON_SALE_REGEX = re.compile(
    r"\b(?:unregistered|un-registered|not\s+registered|brand\s*new(?!\s+condition)|brandnew|"
    r"reconditioned|recondition|zero\s+mileage|0\s*km|rent\s*a\s*car|for\s+rent|"
    r"for\s+hire|spare\s+parts|wanted)\b",
    re.IGNORECASE,
)

# Brand standardization map (handles uppercase, abbreviations, and common typos)
BRAND_MAP = {
    "toyota": "Toyota",
    "toyoto": "Toyota",
    "toyota kdh": "Toyota",
    "honda": "Honda",
    "suzuki": "Suzuki",
    "suzuki alto 800": "Suzuki",
    "maruti": "Maruti Suzuki",
    "maruti suzuki": "Maruti Suzuki",
    "nissan": "Nissan",
    "nissan serena": "Nissan",
    "mitsubishi": "Mitsubishi",
    "daihatsu": "Daihatsu",
    "diahatsu": "Daihatsu",
    "datsun": "Datsun",
    "mazda": "Mazda",
    "subaru": "Subaru",
    "hyundai": "Hyundai",
    "kia": "Kia",
    "micro": "Micro",
    "micro (ssangyong)": "Micro",
    "micro action": "Micro",
    "micro kyron": "Micro",
    "actyon": "SsangYong",
    "perodua": "Perodua",
    "tata": "Tata",
    "mahindra": "Mahindra",
    "dfsk": "DFSK",
    "baic": "BAIC",
    "beijing": "BAIC",
    "byd": "BYD",
    "chery": "Chery",
    "zotye": "Zotye",
    "mg": "MG",
    "morris garages": "MG",
    "bmw": "BMW",
    "mercedes": "Mercedes-Benz",
    "mercedes benz": "Mercedes-Benz",
    "mercedes-benz": "Mercedes-Benz",
    "mercedez benz": "Mercedes-Benz",
    "benz": "Mercedes-Benz",
    "audi": "Audi",
    "volkswagen": "Volkswagen",
    "vw": "Volkswagen",
    "volvo": "Volvo",
    "land rover": "Land Rover",
    "range rover": "Land Rover",
    "peugeot": "Peugeot",
    "renault": "Renault",
    "chevrolet": "Chevrolet",
    "ford": "Ford",
    "isuzu": "Isuzu",
    "ssangyong": "SsangYong",
    "ssang yong": "SsangYong",
    "lexus": "Lexus",
    "mini": "Mini",
    "porsche": "Porsche",
    "fiat": "Fiat",
    "daewoo": "Daewoo",
    "proton": "Proton",
    "geely": "Geely",
    "changan": "Changan",
    "jac": "JAC",
    "foton": "Foton",
    "bajaj": "Bajaj",
    "jaguar": "Jaguar",
    "jeep": "Jeep",
    "tesla": "Tesla",
}

# Map common Sri Lankan towns/cities to their official District
CITY_TO_DISTRICT = {
    # Colombo District
    "colombo": "Colombo", "colombo 1": "Colombo", "colombo 2": "Colombo", "colombo 3": "Colombo",
    "colombo 4": "Colombo", "colombo 5": "Colombo", "colombo 6": "Colombo", "colombo 7": "Colombo",
    "colombo 8": "Colombo", "colombo 9": "Colombo", "colombo 10": "Colombo", "colombo 11": "Colombo",
    "colombo 12": "Colombo", "colombo 13": "Colombo", "colombo 14": "Colombo", "colombo 15": "Colombo",
    "dehiwala": "Colombo", "dehiwala-mount lavinia": "Colombo", "mount lavinia": "Colombo", "mt lavinia": "Colombo", "moratuwa": "Colombo",
    "nugegoda": "Colombo", "maharagama": "Colombo", "kotte": "Colombo", "sri jayawardenepura kotte": "Colombo",
    "rajagiriya": "Colombo", "battaramulla": "Colombo", "battaramulla south": "Colombo", "nawala": "Colombo", "kohuwala": "Colombo",
    "boralesgamuwa": "Colombo", "piliyandala": "Colombo", "kesbewa": "Colombo", "homagama": "Colombo",
    "kottawa": "Colombo", "pannipitiya": "Colombo", "malabe": "Colombo", "kaduwela": "Colombo",
    "athanagalla": "Gampaha", "avissawella": "Colombo", "hanwella": "Colombo", "padukka": "Colombo",
    "wellampitiya": "Colombo", "kolonnawa": "Colombo", "angoda": "Colombo", "rathmalana": "Colombo",
    "ratmalana": "Colombo", "thalawathugoda": "Colombo", "pelawatte": "Colombo", "hokandara": "Colombo",
    "mulleriyawa": "Colombo", "bambalapitiya": "Colombo", "wellawatte": "Colombo", "kollupitiya": "Colombo", "borella": "Colombo",
    "narahenpita": "Colombo", "dematagoda": "Colombo", "kotahena": "Colombo", "mattakkuliya": "Colombo",
    # Gampaha District
    "gampaha": "Gampaha", "negombo": "Gampaha", "wattala": "Gampaha", "kelaniya": "Gampaha",
    "kadawatha": "Gampaha", "kiribathgoda": "Gampaha", "ja-ela": "Gampaha", "ja ela": "Gampaha",
    "kandana": "Gampaha", "ragama": "Gampaha", "minuwangoda": "Gampaha", "divulapitiya": "Gampaha",
    "mirigama": "Gampaha", "veyangoda": "Gampaha", "nittambuwa": "Gampaha", "delgoda": "Gampaha",
    "dompe": "Gampaha", "biyagama": "Gampaha", "seeduwa": "Gampaha", "katunayake": "Gampaha",
    "ganemulla": "Gampaha", "yakkala": "Gampaha", "mabola": "Gampaha", "hendala": "Gampaha",
    "peliyagoda": "Gampaha", "welisara": "Gampaha",
    # Kalutara District
    "kalutara": "Kalutara", "panadura": "Kalutara", "horana": "Kalutara", "horana south": "Kalutara", "bandaragama": "Kalutara",
    "beruwala": "Kalutara", "aluthgama": "Kalutara", "matugama": "Kalutara", "wadduwa": "Kalutara",
    "ingiriya": "Kalutara", "bulathsinhala": "Kalutara",
    # Central Province
    "kandy": "Kandy", "peradeniya": "Kandy", "katugastota": "Kandy", "gampola": "Kandy",
    "nawalapitiya": "Kandy", "ampitiya": "Kandy", "digana": "Kandy", "kundasale": "Kandy",
    "pilimathalawa": "Kandy", "gelioya": "Kandy", "wattegama": "Kandy", "akurana": "Kandy",
    "kadugannawa": "Kandy", "godahena": "Kandy",
    "matale": "Matale", "dambulla": "Matale", "galewela": "Matale", "ukuwela": "Matale",
    "nuwara eliya": "Nuwara Eliya", "hatton": "Nuwara Eliya", "talawakele": "Nuwara Eliya",
    # Southern Province
    "galle": "Galle", "baddegama": "Galle", "ambalangoda": "Galle", "hikkaduwa": "Galle",
    "elpitiya": "Galle", "karapitiya": "Galle", "ahangama": "Galle", "unawatuna": "Galle",
    "matara": "Matara", "weligama": "Matara", "akuressa": "Matara", "dikwella": "Matara",
    "hakmana": "Matara", "kamburupitiya": "Matara",
    "hambantota": "Hambantota", "tangalle": "Hambantota", "tissamaharama": "Hambantota",
    "ambalantota": "Hambantota", "beliatta": "Hambantota",
    # North Western Province
    "kurunegala": "Kurunegala", "kuliyapitiya": "Kurunegala", "narammala": "Kurunegala",
    "polgahawela": "Kurunegala", "wariyapola": "Kurunegala", "pannala": "Kurunegala",
    "nikaweratiya": "Kurunegala", "mawathagama": "Kurunegala", "alawwa": "Kurunegala",
    "giriulla": "Kurunegala", "torayaya": "Kurunegala",
    "puttalam": "Puttalam", "chilaw": "Puttalam", "wennappuwa": "Puttalam",
    "marawila": "Puttalam", "nattandiya": "Puttalam", "dankotuwa": "Puttalam",
    # Sabaragamuwa Province
    "ratnapura": "Ratnapura", "rathnapura": "Ratnapura", "embilipitiya": "Ratnapura",
    "balangoda": "Ratnapura", "pelmadulla": "Ratnapura", "eheliyagoda": "Ratnapura",
    "kuruwita": "Ratnapura", "napawela": "Ratnapura", "karangoda": "Ratnapura",
    "kegalle": "Kegalle", "mawanella": "Kegalle", "warakapola": "Kegalle",
    "rambukkana": "Kegalle", "ruwanwella": "Kegalle", "dehiowita": "Kegalle", "mangalagama": "Kegalle",
    # Uva Province
    "badulla": "Badulla", "bandarawela": "Badulla", "welimada": "Badulla",
    "mahiyanganaya": "Badulla", "ella": "Badulla", "haputale": "Badulla",
    "monaragala": "Monaragala", "moneragala": "Monaragala", "wellawaya": "Monaragala",
    "bibile": "Monaragala",
    # North Central Province
    "anuradhapura": "Anuradhapura", "kekirawa": "Anuradhapura", "medawachchiya": "Anuradhapura",
    "tambuttegama": "Anuradhapura", "eppawala": "Anuradhapura", "kalankuttiya": "Anuradhapura",
    "polonnaruwa": "Polonnaruwa", "kaduruwela": "Polonnaruwa", "hingurakgoda": "Polonnaruwa", "kanthale": "Trincomalee",
    # Northern & Eastern Provinces
    "jaffna": "Jaffna", "chavakachcheri": "Jaffna", "nallur": "Jaffna", "point pedro": "Jaffna", "varany": "Jaffna",
    "kilinochchi": "Kilinochchi", "mannar": "Mannar", "mullaitivu": "Mullaitivu",
    "vavuniya": "Vavuniya",
    "trincomalee": "Trincomalee", "kinniya": "Trincomalee",
    "batticaloa": "Batticaloa", "kattankudy": "Batticaloa", "eravur": "Batticaloa",
    "ampara": "Ampara", "kalmunai": "Ampara", "akkaraipattu": "Ampara", "sainthamaruthu": "Ampara",
}


def is_individual_listing_url(norm_url: str) -> bool:
    """Return True if norm_url points to a specific ad rather than a search/category page."""
    if not norm_url:
        return False
    generic_markers = (
        "/search",
        "/en/ads/",
        "/en/shops/",
        "/car-price-in-sri-lanka",
        "/vehicle/car",
    )
    if any(marker in norm_url for marker in generic_markers):
        return False
    if norm_url.endswith("/vehicle"):
        return False
    return True


def parse_engine_cc(value: object) -> float | None:
    """
    Parse engine displacement into cc, handling formats like '1,500 cc',
    '2.0L Turbo', '2C (2000cc)', and '2.2 CC' (liters mistyped as CC).
    """
    if pd.isna(value):
        return None
    text = str(value).strip().replace(",", "")
    if not text:
        return None

    # 1. Explicit '<3-4 digits> cc' (e.g., '2C (2000cc)', '2.0L TFSI (2000cc)')
    cc_match = re.search(r"\b(\d{3,4})\s*cc\b", text, re.IGNORECASE)
    if cc_match:
        return float(cc_match.group(1))

    # 2. Explicit liters anywhere in text (e.g., '2.2L Diesel', '2.0L Turbo')
    liter_match = re.search(r"\b(\d+(?:\.\d+)?)\s*l(?:iters?|itres?)?\b", text, re.IGNORECASE)
    if liter_match:
        return float(liter_match.group(1)) * 1000.0

    # 3. Decimal liters written with 'cc' (e.g., '2.2 CC')
    dec_cc = re.match(r"^(\d+\.\d+)\s*cc$", text, re.IGNORECASE)
    if dec_cc:
        val = float(dec_cc.group(1))
        if 0.5 <= val <= 8.0:
            return val * 1000.0

    return parse_number(text)


def normalize_url(url: object) -> str:
    """Normalize listing URL for reliable duplicate detection."""
    if pd.isna(url):
        return ""
    text = str(url).strip()
    if not text:
        return ""
    return text.split("?")[0].rstrip("/").lower()


def parse_number(value: object) -> float | None:
    """
    Extract a numeric value from text like 'Rs. 9,500,000/-', '80,500 km', or '1,500cc'.
    Returns None if missing or unparseable.
    """
    if pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None

    # Handle explicit engine displacement in liters like '1.5L' or '1.5 L'
    liter_match = re.match(r"^(\d+(?:\.\d+)?)\s*l(?:iters?|itres?)?$", text, re.IGNORECASE)
    if liter_match:
        return float(liter_match.group(1)) * 1000.0

    # Remove commas and extract the first numeric token
    cleaned = text.replace(",", "")
    num_match = re.search(r"-?\d+(?:\.\d+)?", cleaned)
    if not num_match:
        return None
    try:
        return float(num_match.group(0))
    except ValueError:
        return None


def standardize_brand(value: object) -> str:
    """Standardize vehicle manufacturer names."""
    if pd.isna(value):
        return ""
    raw = re.sub(r"^[\s\-=*•]+", "", str(value).strip())
    raw = re.sub(r"\s+", " ", raw).strip()
    if not raw:
        return ""
    key = raw.lower()
    if key in ("other", "other brand", "unknown", "n/a", "none"):
        return ""
    if key in BRAND_MAP:
        return BRAND_MAP[key]
    return raw.title()


def standardize_model(model_val: object, brand_clean: str) -> str:
    """Clean and standardize vehicle model names without inventing missing values."""
    if pd.isna(model_val):
        return ""
    raw = re.sub(r"^[\s\-=*•]+", "", str(model_val).strip())
    raw = re.sub(r"\s+", " ", raw).strip()
    if not raw:
        return ""

    # Remove redundant brand prefix if present (e.g., 'Toyota Aqua' -> 'Aqua')
    if brand_clean and raw.lower().startswith(brand_clean.lower() + " "):
        raw = raw[len(brand_clean) + 1:].strip()

    if raw.lower() in ("other", "other model", "unknown", "n/a", "none"):
        return ""

    # Common model spelling normalizations
    lowered = raw.lower()
    if lowered in ("wagonr", "wagon-r", "wagon r"):
        return "Wagon R"
    if lowered in ("crv", "cr-v"):
        return "CR-V"
    if lowered in ("hrv", "hr-v"):
        return "HR-V"
    if lowered in ("rav4", "rav 4"):
        return "RAV4"
    if lowered in ("c-hr", "chr"):
        return "C-HR"

    # Keep short uppercase codes intact, otherwise title-case cleanly
    words = []
    for word in raw.split():
        if len(word) <= 3 and word.isupper():
            words.append(word)
        elif word.lower() in ("ex", "dx", "lx", "gx", "gl", "gt", "rs", "se", "le", "xle", "amg", "gti"):
            words.append(word.upper())
        else:
            words.append(word.capitalize())
    return " ".join(words)


def standardize_transmission(value: object) -> str:
    """Map transmission text to Automatic, Manual, Other, or empty if missing."""
    if pd.isna(value):
        return ""
    text = str(value).strip().lower()
    if not text:
        return ""
    if any(k in text for k in ("auto", "cvt", "tiptronic", "steptronic", "dct", "dsg", "amt")):
        return "Automatic"
    if "manual" in text or text in ("mt", "stick"):
        return "Manual"
    return "Other"


def standardize_fuel_type(value: object) -> str:
    """Map fuel type text to Petrol, Diesel, Hybrid, Electric, Other, or empty if missing."""
    if pd.isna(value):
        return ""
    text = str(value).strip().lower()
    if not text:
        return ""
    if "hybrid" in text or "phev" in text:
        return "Hybrid"
    if "electric" in text or text in ("ev", "bev"):
        return "Electric"
    if "diesel" in text:
        return "Diesel"
    if "petrol" in text or "gasoline" in text:
        return "Petrol"
    return "Other"


def standardize_vehicle_type(value: object) -> str:
    """Map body type text to standard categories (Sedan, Hatchback, SUV, Wagon, Van, etc.)."""
    if pd.isna(value):
        return ""
    text = re.sub(r"^[\s\-=*•]+", "", str(value).strip()).lower()
    if not text:
        return ""
    if any(k in text for k in ("sedan", "saloon")):
        return "Sedan"
    if "hatchback" in text:
        return "Hatchback"
    if any(k in text for k in ("suv", "4x4", "crossover", "jeep")):
        return "SUV"
    if any(k in text for k in ("wagon", "estate")):
        return "Wagon"
    if "minivan" in text or "mpv" in text:
        return "MPV"
    if "van" in text:
        return "Van"
    if any(k in text for k in ("pickup", "double cab", "single cab", "cab")):
        return "Pickup"
    if "convertible" in text or "cabriolet" in text:
        return "Convertible"
    if "coupe" in text:
        return "Coupe"
    if text == "other":
        return "Other"
    # Ignore non-body-type text such as 'Nano Coated', 'Closed', 'Covered'
    return ""


def standardize_district(value: object) -> str:
    """Map Sri Lankan city/town names to District where known; return '' for invalid placeholders."""
    if pd.isna(value):
        return ""
    raw = re.sub(r"\s+", " ", str(value).strip())
    # Treat numeric/ID placeholders like '1,1' as missing
    if not raw or not re.search(r"[a-zA-Z]", raw):
        return ""
    # Strip trailing 'district' if present
    cleaned = re.sub(r"\s+district$", "", raw, flags=re.IGNORECASE).strip()
    key = cleaned.lower()
    if key in CITY_TO_DISTRICT:
        return CITY_TO_DISTRICT[key]
    return cleaned.title()


def normalize_base_model(brand: str, model: str) -> str:
    """
    Map trim/grade variants to a canonical base model key so identical or
    similar vehicles (e.g., 'Wagon R FX' and 'Wagon R Stingray', 'Corolla Axio'
    and 'Axio WxB', 'Sunny FB15' and 'FB 15') can share known specs.
    """
    b = brand.lower().strip()
    m = re.sub(r"[-/]", " ", model.lower().strip())
    m = re.sub(r"\s+", " ", m).strip().replace("landcruiser", "land cruiser")

    # Multi-word / trim-heavy Sri Lankan models
    prefix_rules = [
        ("toyota", ("corolla axio", "axio"), "axio"),
        ("toyota", ("corolla fielder", "fielder"), "fielder"),
        ("toyota", ("land cruiser prado", "prado"), "prado"),
        ("toyota", ("land cruiser",), "land cruiser"),
        ("toyota", ("c hr", "chr"), "c-hr"),
        ("toyota", ("rav 4", "rav4"), "rav4"),
        ("toyota", ("hiace",), "hiace"),
        ("toyota", ("kdh",), "kdh"),
        ("toyota", ("hilux",), "hilux"),
        ("toyota", ("roomy",), "roomy"),
        ("toyota", ("raize",), "raize"),
        ("toyota", ("yaris",), "yaris"),
        ("toyota", ("vitz",), "vitz"),
        ("toyota", ("aqua",), "aqua"),
        ("toyota", ("prius",), "prius"),
        ("toyota", ("premio",), "premio"),
        ("toyota", ("allion",), "allion"),
        ("toyota", ("passo",), "passo"),
        ("toyota", ("corolla",), "corolla"),
        ("toyota", ("corona",), "corona"),
        ("toyota", ("carina",), "carina"),
        ("toyota", ("starlet",), "starlet"),
        ("suzuki", ("wagon r", "wagonr"), "wagon r"),
        ("suzuki", ("every",), "every"),
        ("suzuki", ("alto",), "alto"),
        ("suzuki", ("swift",), "swift"),
        ("suzuki", ("spacia",), "spacia"),
        ("suzuki", ("celerio",), "celerio"),
        ("honda", ("fit shuttle", "shuttle"), "fit shuttle"),
        ("honda", ("n box", "nbox"), "n-box"),
        ("honda", ("cr v", "crv"), "cr-v"),
        ("honda", ("hr v", "hrv"), "hr-v"),
        ("honda", ("civic",), "civic"),
        ("honda", ("vezel",), "vezel"),
        ("honda", ("fit",), "fit"),
        ("honda", ("grace",), "grace"),
        ("nissan", ("fb15", "fb 15"), "fb15"),
        ("nissan", ("fb14", "fb 14"), "fb14"),
        ("nissan", ("x trail", "xtrail"), "x-trail"),
        ("nissan", ("clipper",), "clipper"),
        ("nissan", ("dayz",), "dayz"),
        ("nissan", ("sunny",), "sunny"),
        ("mitsubishi", ("montero", "shogun"), "montero"),
        ("mitsubishi", ("lancer",), "lancer"),
        ("mitsubishi", ("outlander", "out lander"), "outlander"),
        ("mitsubishi", ("eclipse",), "eclipse cross"),
        ("mitsubishi", ("ek wagon",), "ek wagon"),
        ("daihatsu", ("mira",), "mira"),
        ("land rover", ("range rover sport",), "range rover sport"),
        ("land rover", ("range rover",), "range rover"),
        ("land rover", ("discovery",), "discovery"),
        ("land rover", ("defender",), "defender"),
        ("dfsk", ("i auto", "glory i auto"), "i-auto"),
        ("micro", ("panda",), "panda"),
        ("perodua", ("bezza",), "bezza"),
        ("perodua", ("axia",), "axia"),
        ("kia", ("sorento",), "sorento"),
        ("kia", ("sportage",), "sportage"),
        ("kia", ("picanto",), "picanto"),
    ]
    for target_brand, keywords, canonical in prefix_rules:
        if b == target_brand and any(kw in m for kw in keywords):
            return canonical

    if b == "mercedes-benz":
        cls_match = re.match(r"^([a-z]+\s*\d{3})", m)
        if cls_match:
            return cls_match.group(1).replace(" ", "")
    if b == "bmw":
        ser_match = re.match(r"^(3\d{2}|5\d{2}|7\d{2}|x\d)", m)
        if ser_match:
            return ser_match.group(1)
    if b == "audi":
        aud_match = re.match(r"^([aq]\d)", m)
        if aud_match:
            return aud_match.group(1)

    return m.split()[0] if m else ""


def _group_mode(series: pd.Series):
    """Return the most frequent non-null value in a group, or pd.NA if empty."""
    non_null = series.dropna()
    if non_null.empty:
        return pd.NA
    return non_null.value_counts().index[0]


def impute_from_similar_vehicles(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Fill missing transmission, fuel_type, and engine_cc using identical or
    similar vehicles already present in the dataset (no external fabrication).
    """
    df = df.copy()
    df["_base_model"] = [normalize_base_model(b, m) for b, m in zip(df["brand"], df["model"])]
    df["_era"] = (df["year"] // 5) * 5

    # Explicit cues directly inside the vehicle's own brand/model string
    ev_mask = df["fuel_type"].isna() & (
        (df["brand"] == "Tesla") | df["model"].str.contains(r"\belectric\b", case=False, na=False)
    )
    df.loc[ev_mask, "fuel_type"] = "Electric"

    hybrid_mask = df["fuel_type"].isna() & (
        df["model"].str.contains(r"\bhybrid\b", case=False, na=False)
        | df["_base_model"].isin(["aqua", "prius"])
    )
    df.loc[hybrid_mask, "fuel_type"] = "Hybrid"

    # Extract explicit liter displacement from model name (e.g., 'Eclipse Cross 1.5 GLS', 'Almaz 1.5l')
    cc_missing = df["engine_cc"].isna()
    if cc_missing.any():
        liters_in_model = df.loc[cc_missing, "model"].str.extract(r"\b([1-5]\.\d)\s*l?\b", flags=re.IGNORECASE)[0]
        valid_liters = pd.to_numeric(liters_in_model, errors="coerce")
        valid_liters = valid_liters[valid_liters.notna()]
        df.loc[valid_liters.index, "engine_cc"] = (valid_liters * 1000).round().astype("Int64")

    # Cross-brand SsangYong/Micro Actyon sharing
    df["_peer_brand"] = df["brand"].where(df["_base_model"] != "actyon", "SsangYong/Micro")

    imputation_stats = {}
    tiers = [
        ("exact_brand_model_year", ["brand", "model", "year"]),
        ("brand_basemodel_year", ["_peer_brand", "_base_model", "year"]),
        ("brand_basemodel_5yr_era", ["_peer_brand", "_base_model", "_era"]),
        ("brand_model_all_years", ["brand", "model"]),
        ("brand_basemodel_all_years", ["_peer_brand", "_base_model"]),
    ]

    for col in ("transmission", "fuel_type", "engine_cc"):
        before_missing = int(df[col].isna().sum())
        for _, group_cols in tiers:
            missing_idx = df[col].isna()
            if not missing_idx.any():
                break
            group_modes = df.groupby(group_cols)[col].transform(_group_mode)
            fill_mask = missing_idx & group_modes.notna()
            if fill_mask.any():
                df.loc[fill_mask, col] = group_modes.loc[fill_mask]
        after_missing = int(df[col].isna().sum())
        imputation_stats[col] = {
            "before": before_missing,
            "filled": before_missing - after_missing,
            "after": after_missing,
        }

    df = df.drop(columns=["_base_model", "_era", "_peer_brand"])
    return df, imputation_stats


def clean_dataset() -> None:
    """Run the full cleaning pipeline and write cleaned CSV + summary report."""
    if not RAW_CSV_PATH.exists():
        raise FileNotFoundError(f"Raw data file not found: {RAW_CSV_PATH}")

    raw_df = pd.read_csv(RAW_CSV_PATH, dtype=str, keep_default_na=False)
    # Skip any accidental repeated header rows inside raw_vehicle_data.csv
    raw_df = raw_df[raw_df["brand"].str.strip().str.lower() != "brand"].copy()
    total_raw = len(raw_df)

    # Track counts for collection_summary.txt
    stats = {
        "raw_total": total_raw,
        "duplicates_removed": 0,
        "rejected_unregistered_or_non_sale": 0,
        "rejected_missing_price": 0,
        "rejected_invalid_price": 0,
        "rejected_missing_essential": 0,
        "rejected_invalid_values": 0,
    }

    # 1. Remove duplicates using individual listing URLs when available;
    #    rows with missing or shared search/category URLs are kept and deduplicated by specs later.
    url_series = raw_df.get("listing_url", pd.Series([""] * len(raw_df), index=raw_df.index))
    raw_df["_norm_url"] = url_series.apply(normalize_url)
    is_indiv = raw_df["_norm_url"].apply(is_individual_listing_url)

    indiv_df = raw_df[is_indiv].drop_duplicates(subset=["_norm_url"], keep="first")
    shared_or_empty_df = raw_df[~is_indiv]
    df_dedup = pd.concat([indiv_df, shared_or_empty_df], ignore_index=False).sort_index()
    stats["duplicates_removed"] = len(raw_df) - len(df_dedup)
    raw_df = df_dedup.copy()

    # 2. Exclude non-registered / brand-new / reconditioned / rental / parts ads
    status_col = raw_df.get("listing_status", pd.Series([""] * len(raw_df), index=raw_df.index))
    title_col = raw_df.get("ad_title", pd.Series([""] * len(raw_df), index=raw_df.index))
    is_bad_status = status_col.isin(["unregistered_or_new", "non_sale_or_rental"])
    is_bad_text = (
        title_col.str.contains(UNREGISTERED_OR_NON_SALE_REGEX, na=False)
        | url_series.reindex(raw_df.index, fill_value="").str.contains(UNREGISTERED_OR_NON_SALE_REGEX, na=False)
        | raw_df["model"].str.contains(UNREGISTERED_OR_NON_SALE_REGEX, na=False)
    )
    keep_mask = ~(is_bad_status | is_bad_text)
    stats["rejected_unregistered_or_non_sale"] = int((~keep_mask).sum())
    df = raw_df[keep_mask].copy()

    # 3. Parse numeric price and remove missing/invalid prices
    df["price_lkr"] = df["price_lkr"].apply(parse_number)
    missing_price_mask = df["price_lkr"].isna()
    stats["rejected_missing_price"] = int(missing_price_mask.sum())
    df = df[~missing_price_mask].copy()

    invalid_price_mask = df["price_lkr"] < MIN_VALID_PRICE_LKR
    stats["rejected_invalid_price"] = int(invalid_price_mask.sum())
    df = df[~invalid_price_mask].copy()
    df["price_lkr"] = df["price_lkr"].round().astype("Int64")

    # 4. Standardize brand & model and enforce essential vehicle information
    df["brand"] = df["brand"].apply(standardize_brand)
    df["model"] = [standardize_model(m, b) for m, b in zip(df["model"], df["brand"])]
    df["year"] = df["year"].apply(parse_number)

    missing_essential_mask = (df["brand"] == "") | (df["model"] == "") | df["year"].isna()
    stats["rejected_missing_essential"] = int(missing_essential_mask.sum())
    df = df[~missing_essential_mask].copy()

    # 5. Parse mileage & engine_cc, and remove obviously invalid years/negative mileages
    df["mileage_km"] = df["mileage_km"].apply(parse_number)
    df["engine_cc"] = df["engine_cc"].apply(parse_engine_cc)

    invalid_year_mask = (df["year"] < MIN_VALID_YEAR) | (df["year"] > MAX_VALID_YEAR)
    invalid_mileage_mask = df["mileage_km"].notna() & ((df["mileage_km"] < 0) | (df["mileage_km"] > MAX_VALID_MILEAGE_KM))

    invalid_values_mask = invalid_year_mask | invalid_mileage_mask
    stats["rejected_invalid_values"] = int(invalid_values_mask.sum())
    df = df[~invalid_values_mask].copy()

    # Out-of-range optional engine_cc (e.g., typo '20000' or truncated '< 600' on non-Bajaj cars) is cleared to NA
    invalid_cc_mask = df["engine_cc"].notna() & (
        (df["engine_cc"] > 10_000)
        | ((df["engine_cc"] < 600) & (df["brand"] != "Bajaj"))
        | (df["engine_cc"] < 150)
    )
    df.loc[invalid_cc_mask, "engine_cc"] = pd.NA

    df["year"] = df["year"].round().astype("Int64")
    df["mileage_km"] = df["mileage_km"].round().astype("Int64")
    df["engine_cc"] = df["engine_cc"].round().astype("Int64")

    # 6. Standardize categorical fields (leaving missing values as NA)
    df["transmission"] = df["transmission"].apply(standardize_transmission).replace("", pd.NA)
    df["fuel_type"] = df["fuel_type"].apply(standardize_fuel_type).replace("", pd.NA)
    df["source"] = df.get("source", pd.Series([""] * len(df), index=df.index)).astype(str).str.strip()

    # Deduplicate rows that lacked individual listing URLs using all ML columns
    indiv_clean = df[df["_norm_url"].apply(is_individual_listing_url)]
    shared_clean = df[~df["_norm_url"].apply(is_individual_listing_url)]
    before_spec_dedup = len(shared_clean)
    shared_clean = shared_clean.drop_duplicates(subset=FINAL_COLUMNS, keep="first")
    stats["duplicates_removed"] += before_spec_dedup - len(shared_clean)

    df = pd.concat([indiv_clean, shared_clean], ignore_index=False).sort_index()

    # 7. Fill missing transmission, fuel_type, engine_cc from identical/similar vehicles in dataset
    df, imputation_stats = impute_from_similar_vehicles(df)

    cleaned_df = df[FINAL_COLUMNS].reset_index(drop=True)
    cleaned_df.to_csv(CLEANED_CSV_PATH, index=False)

    # 7. Identify extreme price outliers via IQR for manual inspection (not blindly deleted)
    q1 = cleaned_df["price_lkr"].quantile(0.25)
    q3 = cleaned_df["price_lkr"].quantile(0.75)
    iqr = q3 - q1
    lower_fence = max(0, q1 - 1.5 * iqr)
    upper_fence = q3 + 1.5 * iqr
    outliers_df = cleaned_df[(cleaned_df["price_lkr"] > upper_fence) | (cleaned_df["price_lkr"] < lower_fence)]

    # 8. Build collection_summary.txt
    total_rejected = (
        stats["rejected_unregistered_or_non_sale"]
        + stats["rejected_missing_price"]
        + stats["rejected_invalid_price"]
        + stats["rejected_missing_essential"]
        + stats["rejected_invalid_values"]
    )

    lines = [
        "Sri Lankan Used Vehicle Price Prediction - Collection & Cleaning Summary",
        "=" * 72,
        f"Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "1. Record Counts",
        f"  Raw records collected:                {stats['raw_total']}",
        f"  Duplicates removed:                   {stats['duplicates_removed']}",
        f"  Rejected (unregistered/new/non-sale): {stats['rejected_unregistered_or_non_sale']}",
        f"  Rejected (missing price):             {stats['rejected_missing_price']}",
        f"  Rejected (invalid price < {MIN_VALID_PRICE_LKR:,} LKR): {stats['rejected_invalid_price']}",
        f"  Rejected (missing brand/model/year):  {stats['rejected_missing_essential']}",
        f"  Rejected (invalid year/mileage):      {stats['rejected_invalid_values']}",
        f"  Total rejected (after dedup):         {total_rejected}",
        f"  Final cleaned records (ML-ready):     {len(cleaned_df)}",
        "",
        "2. Data Sources (from Raw Valid Records)",
    ]
    for src, cnt in df["source"].replace("", "unspecified").value_counts().items():
        lines.append(f"  - {src}: {cnt} records")

    lines.extend(["", "3. Missing Values & Peer-Based Imputation in Cleaned Dataset"])
    for col in FINAL_COLUMNS:
        miss = int(cleaned_df[col].isna().sum())
        pct = (miss / len(cleaned_df) * 100.0) if len(cleaned_df) else 0.0
        if col in imputation_stats:
            st = imputation_stats[col]
            lines.append(
                f"  - {col:<14}: {miss:>4} missing ({pct:5.1f}%) "
                f"[before peer imputation: {st['before']}, filled: {st['filled']}]"
            )
        else:
            lines.append(f"  - {col:<14}: {miss:>4} missing ({pct:5.1f}%)")

    lines.extend(["", "4. Top 10 Brands in Cleaned Dataset"])
    for brand, cnt in cleaned_df["brand"].value_counts().head(10).items():
        lines.append(f"  - {brand:<18}: {cnt}")

    lines.extend([
        "",
        "5. Price Summary & Extreme Outliers (IQR Method - Kept for Inspection)",
        f"  Q1: {int(q1):,} LKR | Median: {int(cleaned_df['price_lkr'].median()):,} LKR | Q3: {int(q3):,} LKR",
        f"  IQR Lower Fence: {int(lower_fence):,} LKR | IQR Upper Fence: {int(upper_fence):,} LKR",
        f"  Flagged outliers count: {len(outliers_df)}",
    ])
    for _, row in outliers_df.sort_values("price_lkr", ascending=False).head(15).iterrows():
        lines.append(
            f"  - {row['year']} {row['brand']} {row['model']} | "
            f"{int(row['price_lkr']):,} LKR"
        )

    SUMMARY_TXT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[clean] Saved {len(cleaned_df)} cleaned records to {CLEANED_CSV_PATH}")
    print(f"[clean] Saved summary report to {SUMMARY_TXT_PATH}")


if __name__ == "__main__":
    clean_dataset()
