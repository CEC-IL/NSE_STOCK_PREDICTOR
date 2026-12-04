from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
NEWS_DIR = PROJECT_ROOT / "data" / "news"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

MASTER_FILE = DATA_DIR / "nse_master_standardized.csv"
MODELING_FILE = DATA_DIR / "nse_modeling_dataset.csv"
PREPROCESSOR_FILE = (
    DATA_DIR / "model_inputs" / "preprocessed" / "preprocessing_objects.joblib"
)

LIQUIDITY_FILE = (
    REPORT_DIR / "liquidity" / "ordinary_share_liquidity_classification.csv"
)
UNIVERSE_FILE = REPORT_DIR / "liquidity" / "classified_instrument_universe.csv"

# Focus liquid stocks + major NSE indices highlighted in the project blueprint
BLUEPRINT_FOCUS_TICKERS = [
    "SCOM",
    "EQTY",
    "KCB",
    "EABL",
    "SCBK",
    "COOP",
    "ABSA",
    "BAT",
    "KEGN",
    "KPLC",
    "NCBA",
    "BAMB",
    "DTK",
    "KNRE",
    "JUB",
    "^NASI",
    "^N20I",
]

CMA_DISCLAIMER = (
    "Forecasts are for internal research and decision support only. They are not "
    "investment advice, and past performance does not guarantee future results. "
    "Any real investment decision should involve a licensed adviser regulated by "
    "the Capital Markets Authority (CMA)."
)

# Standard approximate NSE retail round-trip transaction cost (brokerage + CMA + NSE + CDSC + VAT)
NSE_ONE_WAY_COST_PCT = 1.75
