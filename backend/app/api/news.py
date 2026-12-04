from fastapi import APIRouter, HTTPException, Query

from backend.app.schemas.prediction import SentimentAnalyzeRequest
from backend.app.services.news_sentiment import (
    analyze_financial_text,
    get_news_items,
    get_sentiment_summary,
)

router = APIRouter(prefix="/api")


@router.get("/news")
def list_news(
    code: str | None = None,
    sentiment: str | None = None,
    category: str | None = None,
    q: str | None = None,
    limit: int = Query(default=100, ge=1, le=200),
):
    """Return collected NSE corporate announcements enriched with tickers and sentiment."""
    try:
        items = get_news_items()

        if code:
            norm = code.strip().upper()
            items = [item for item in items if norm in item["tickers"]]

        if sentiment:
            target = sentiment.strip().lower()
            items = [item for item in items if item["sentiment"].lower() == target]

        if category:
            target_cat = category.strip().lower()
            items = [item for item in items if item["category"].lower() == target_cat]

        if q:
            search = q.strip().lower()
            items = [
                item
                for item in items
                if search in item["title"].lower()
                or search in (item["excerpt"] or "").lower()
                or any(search in t.lower() for t in item["tickers"])
            ]

        return {
            "total": len(items),
            "results": items[:limit],
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/sentiment/summary")
def sentiment_summary():
    """Return aggregate sentiment counts and per-ticker sentiment scores."""
    try:
        return get_sentiment_summary()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/sentiment/analyze")
def analyze_sentiment_endpoint(payload: SentimentAnalyzeRequest):
    """Analyze custom financial news headline or NSE disclosure text."""
    if not payload.text.strip():
        raise HTTPException(status_code=400, detail="Text must not be empty.")
    return analyze_financial_text(payload.text, title=payload.title)
