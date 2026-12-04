from functools import lru_cache
from pathlib import Path
import re

import pandas as pd

from backend.app.core.config import NEWS_DIR
from backend.app.services.market_data import get_master_data


# Mapping of company name patterns / keywords to NSE ticker codes
COMPANY_TICKER_PATTERNS: list[tuple[str, str]] = [
    (r"\bsafaricom\b", "SCOM"),
    (r"\bequity\s*(bank|group)?\b", "EQTY"),
    (r"\bkcb\b|\bkenya\s+commercial\s+bank\b", "KCB"),
    (r"\bco-?operative\s+bank\b|\bcoop\b", "COOP"),
    (r"\babsa\b|\bbarclays\b", "ABSA"),
    (r"\bstandard\s+chartered\b|\bscbk\b", "SCBK"),
    (r"\bncba\b", "NCBA"),
    (r"\bi\s*&\s*m\b|\bim\s+holdings\b", "IMH"),
    (r"\bdiamond\s+trust\b|\bdtk\b", "DTK"),
    (r"\bbk\s+group\b", "BKG"),
    (r"\bnational\s+bank\b|\bnbk\b", "NBK"),
    (r"\bhousing\s+finance\b|\bhf\s+group\b|\bhfck\b", "HFCK"),
    (r"\beabl\b|\beast\s+african\s+breweries\b", "EABL"),
    (r"\bbat\s+kenya\b|\bbritish\s+american\s+tobacco\b", "BAT"),
    (r"\bkenya\s+re\b|\bkenya-re\b|\bknre\b", "KNRE"),
    (r"\bbritam\b", "BRIT"),
    (r"\bstanbic\b|\bsbic\b", "SBIC"),
    (r"\bjubilee\b", "JUB"),
    (r"\bliberty\s+kenya\b", "LBTY"),
    (r"\bsanlam\b", "SLAM"),
    (r"\bcic\s+insurance\b", "CIC"),
    (r"\bnation\s+media\b|\bnmg\b", "NMG"),
    (r"\bstandard\s+group\b", "SGL"),
    (r"\bwpp\s+scangroup\b|\bscangroup\b", "SCAN"),
    (r"\bkengen\b", "KEGN"),
    (r"\bkenya\s+power\b|\bkplc\b", "KPLC"),
    (r"\bumeme\b", "UMME"),
    (r"\btotal\s*(kenya|energies)?\b", "TOTL"),
    (r"\bkenya\s+airways\b|\bkq\b", "KQ"),
    (r"\bcentum\b|\bctum\b", "CTUM"),
    (r"\btrans-?century\b", "TCL"),
    (r"\bbamburi\b", "BAMB"),
    (r"\beast\s+african\s+cables\b|\be\.?a\.?\s*cables\b", "CABL"),
    (r"\bcrown\s+paints\b", "CRWN"),
    (r"\bcarbacid\b", "CARB"),
    (r"\bboc\s+kenya\b", "BOC"),
    (r"\bunga\s+group\b", "UNGA"),
    (r"\bsasini\b", "SASN"),
    (r"\bkakuzi\b", "KUKZ"),
    (r"\bwilliamson\s+tea\b", "WTK"),
    (r"\bkapchorua\b", "KAPC"),
    (r"\blimuru\s+tea\b", "LIMT"),
    (r"\bhome\s+afrika\b", "HAFR"),
    (r"\btps\s+eastern\s+africa\b|\bserena\b", "TPSE"),
    (r"\bnairobi\s+business\s+ventures\b|\bnbv\b", "NBV"),
    (r"\bhomeboyz\b", "HBE"),
    (r"\bkurwitu\b", "KURV"),
    (r"\bfahari\b|\bfahr\b", "FAHR"),
    (r"\bnewgold\b", "GLD"),
    (r"\bsameer\b", "SMER"),
    (r"\bflame\s+tree\b", "FTGH"),
    (r"\blonghorn\b", "LKL"),
    (r"\bnse\s+plc\b|\bnairobi\s+securities\s+exchange\b", "NSE"),
]

POSITIVE_LEXICON: dict[str, float] = {
    "profit growth": 1.6,
    "dividend": 1.4,
    "final dividend": 1.5,
    "interim dividend": 1.3,
    "bonus issue": 1.3,
    "pleased to announce": 1.0,
    "approved": 0.9,
    "cma granted": 1.1,
    "strong performance": 1.5,
    "record revenue": 1.6,
    "increase in profit": 1.6,
    "earnings growth": 1.5,
    "acquisition": 0.7,
    "expansion": 1.0,
    "audited financial": 0.4,
    "audited group": 0.4,
    "audited results": 0.4,
    "takeover exemption": 0.5,
    "rights issue": 0.3,
    "strategic": 0.5,
    "surged": 1.4,
    "rally": 1.3,
    "outperform": 1.2,
    "resilient": 1.0,
}

NEGATIVE_LEXICON: dict[str, float] = {
    "profit warning": -2.2,
    "delay in publication": -1.5,
    "delay in the publication": -1.5,
    "delayed": -1.2,
    "ongoing investigation": -1.8,
    "investigation": -1.3,
    "loss": -1.4,
    "net loss": -1.8,
    "decline in earnings": -1.6,
    "suspension": -1.8,
    "default": -1.9,
    "warning": -1.3,
    "uncertain": -0.9,
    "risk": -0.6,
    "downturn": -1.2,
    "inflation": -0.6,
    "currency pressure": -1.0,
    "depreciation": -0.9,
    "drop": -0.9,
    "slump": -1.4,
    "decline": -1.0,
    "adverse": -1.2,
}


def extract_tickers(text: str) -> list[str]:
    """Identify NSE tickers mentioned in announcement text or headline."""
    lower = text.lower()
    matched: list[str] = []
    for pattern, code in COMPANY_TICKER_PATTERNS:
        if re.search(pattern, lower) and code not in matched:
            matched.append(code)
    return matched


def classify_category(title: str, body: str = "") -> str:
    combined = f"{title} {body}".lower()
    if "profit warning" in combined:
        return "Profit Warning"
    if "delay" in combined:
        return "Delayed Filing"
    if "dividend" in combined or "agm" in combined:
        return "Dividend & AGM"
    if "takeover" in combined or "rights issue" in combined or "exemption" in combined:
        return "Corporate Action"
    if "financial" in combined or "results" in combined or "unaudited" in combined or "audited" in combined:
        return "Financial Results"
    return "Corporate Notice"


def analyze_financial_text(text: str, title: str | None = None) -> dict:
    """Rule-based Kenyan financial news sentiment & ticker attribution."""
    combined = f"{title or ''} {text}".strip()
    lower = combined.lower()

    score = 0.0
    matched_positive: list[str] = []
    matched_negative: list[str] = []

    for phrase, weight in POSITIVE_LEXICON.items():
        if phrase in lower:
            score += weight
            matched_positive.append(phrase)

    for phrase, weight in NEGATIVE_LEXICON.items():
        if phrase in lower:
            score += weight
            matched_negative.append(phrase)

    if score >= 0.45:
        sentiment = "Positive"
    elif score <= -0.45:
        sentiment = "Negative"
    else:
        sentiment = "Neutral"

    confidence = min(0.95, round(0.55 + min(abs(score), 2.5) * 0.16, 2))
    tickers = extract_tickers(combined)
    category = classify_category(title or "", text)

    return {
        "sentiment": sentiment,
        "score": round(score, 3),
        "confidence": confidence,
        "category": category,
        "tickers": tickers,
        "matched_positive": matched_positive,
        "matched_negative": matched_negative,
    }


def _load_extracted_pdf_texts() -> dict[str, str]:
    extracted_dir = NEWS_DIR / "pdf_samples" / "extracted_text"
    texts: dict[str, str] = {}
    if not extracted_dir.exists():
        return texts

    for txt_file in extracted_dir.glob("*.txt"):
        raw = txt_file.read_text(encoding="utf-8", errors="ignore")
        cleaned = re.sub(r"---\s*PAGE\s+\d+\s*---", "", raw).strip()
        texts[txt_file.stem] = cleaned
    return texts


def _match_pdf_slug(url: str, title: str, pdf_texts: dict[str, str]) -> str:
    slug = url.rsplit("/", 1)[-1].replace(".pdf", "").lower()
    if slug in pdf_texts:
        return pdf_texts[slug]
    # Fuzzy match for similar slugs
    norm_title = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    for key, content in pdf_texts.items():
        if key in slug or slug in key or key[:20] in norm_title:
            return content
    return ""


@lru_cache(maxsize=1)
def get_news_items() -> list[dict]:
    """Load and enrich collected NSE corporate announcements with ticker tags and sentiment."""
    csv_path = NEWS_DIR / "nse_2020_pagination_test.csv"
    if not csv_path.exists():
        return []

    df = pd.read_csv(csv_path)
    pdf_texts = _load_extracted_pdf_texts()

    # Build ticker -> company name lookup from master dataset
    master = get_master_data()
    name_map = (
        master.sort_values("date")
        .groupby("code")["name"]
        .last()
        .to_dict()
    )

    items = []
    for idx, row in df.iterrows():
        raw_title = str(row.get("title", "")).strip()
        clean_title = raw_title.replace("---", " — ").replace("-", " ")
        clean_title = re.sub(r"\s+", " ", clean_title).strip()
        url = str(row.get("url", "")).strip()
        year = int(row["year_filter"]) if pd.notna(row.get("year_filter")) else None

        body = _match_pdf_slug(url, raw_title, pdf_texts)
        analysis = analyze_financial_text(body, title=clean_title)
        primary_code = analysis["tickers"][0] if analysis["tickers"] else None

        items.append({
            "id": f"nse-ann-{idx + 1}",
            "year": year,
            "source": "NSE Corporate Announcements Archive",
            "raw_title": raw_title,
            "title": clean_title,
            "url": url,
            "has_extracted_text": bool(body),
            "excerpt": (body[:420] + "...") if len(body) > 420 else (body or "PDF corporate disclosure filed on NSE portal."),
            "full_text": body or None,
            "primary_code": primary_code,
            "primary_name": name_map.get(primary_code) if primary_code else None,
            "tickers": analysis["tickers"],
            "category": analysis["category"],
            "sentiment": analysis["sentiment"],
            "sentiment_score": analysis["score"],
            "confidence": analysis["confidence"],
            "matched_positive": analysis["matched_positive"],
            "matched_negative": analysis["matched_negative"],
        })

    return items


def get_sentiment_summary() -> dict:
    items = get_news_items()
    if not items:
        return {
            "total_announcements": 0,
            "sentiment_counts": {"Positive": 0, "Neutral": 0, "Negative": 0},
            "category_counts": {},
            "ticker_sentiment": [],
            "data_note": "No news announcements found.",
        }

    sentiment_counts = {"Positive": 0, "Neutral": 0, "Negative": 0}
    category_counts: dict[str, int] = {}
    ticker_stats: dict[str, dict] = {}

    for item in items:
        s = item["sentiment"]
        sentiment_counts[s] = sentiment_counts.get(s, 0) + 1
        cat = item["category"]
        category_counts[cat] = category_counts.get(cat, 0) + 1

        for code in item["tickers"]:
            entry = ticker_stats.setdefault(
                code,
                {
                    "code": code,
                    "mentions": 0,
                    "positive": 0,
                    "neutral": 0,
                    "negative": 0,
                    "avg_score": 0.0,
                    "_sum_score": 0.0,
                },
            )
            entry["mentions"] += 1
            entry[s.lower()] += 1
            entry["_sum_score"] += item["sentiment_score"]

    ticker_list = []
    for entry in ticker_stats.values():
        entry["avg_score"] = round(entry["_sum_score"] / entry["mentions"], 3)
        del entry["_sum_score"]
        ticker_list.append(entry)

    ticker_list.sort(key=lambda x: (x["mentions"], abs(x["avg_score"])), reverse=True)

    return {
        "total_announcements": len(items),
        "extracted_pdf_count": sum(1 for i in items if i["has_extracted_text"]),
        "sentiment_counts": sentiment_counts,
        "category_counts": category_counts,
        "ticker_sentiment": ticker_list,
        "data_note": (
            "Derived from collected NSE corporate announcements archive (2020–2021 sample) "
            "and extracted PDF disclosures. Sentiment is scored via financial lexicon rules."
        ),
    }
