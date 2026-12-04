from backend.app.api.data import data_summary
from backend.app.api.market import (
    list_stocks,
    market_overview,
    stock_details,
    stock_history,
)
from backend.app.api.news import (
    analyze_sentiment_endpoint,
    list_news,
    sentiment_summary,
)
from backend.app.api.predictions import (
    get_model_evaluation,
    get_prediction_backtest,
    get_prediction_detail,
    list_predictions,
)
from backend.app.main import health
from backend.app.schemas.prediction import SentimentAnalyzeRequest


def test_health_and_market():
    assert health()["status"] == "healthy"
    overview = market_overview()
    assert overview["dataset_records"] == 300845

    stocks = list_stocks(q="SCOM", limit=5, offset=0)
    assert stocks["total"] >= 1

    scom = stock_details("SCOM")
    assert scom["code"] == "SCOM"

    hist = stock_history("SCOM", limit=30)
    assert hist["count"] == 30


def test_predictions_and_shap_drivers():
    preds = list_predictions(focus_only=True, limit=20)
    assert preds["total"] >= 10
    assert "Capital Markets Authority" in preds["disclaimer"]

    sp = get_prediction_detail("SCOM")
    assert sp["code"] == "SCOM"
    assert 0 <= sp["direction_5d"]["prob_up"] <= 100
    assert sp["return_range_5d"]["q10_return_pct"] <= sp["return_range_5d"]["q90_return_pct"]
    assert len(sp["key_drivers"]) >= 1
    assert len(sp["model_consensus"]) >= 3

    bt = get_prediction_backtest("SCOM")
    assert bt["code"] == "SCOM"
    assert bt["summary"] is not None


def test_evaluation_news_sentiment_and_data():
    ev = get_model_evaluation()
    assert len(ev["model_comparison"]) >= 10
    assert len(ev["walk_forward"]) >= 5
    assert len(ev["backtest_summary"]) == 3

    news = list_news(limit=10)
    assert news["total"] >= 10

    ss = sentiment_summary()
    assert ss["total_announcements"] >= 10

    sent = analyze_sentiment_endpoint(
        SentimentAnalyzeRequest(
            title="Safaricom PLC announces final dividend and strong profit growth",
            text="The Board is pleased to announce record revenue and final dividend.",
        )
    )
    assert sent["sentiment"] == "Positive"
    assert "SCOM" in sent["tickers"]

    summary = data_summary()
    assert summary["pipeline_audit"]["standardized_records"] == 300845


if __name__ == "__main__":
    test_health_and_market()
    test_predictions_and_shap_drivers()
    test_evaluation_news_sentiment_and_data()
    print("ALL BACKEND TESTS PASSED!")
