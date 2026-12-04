from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.data import router as data_router
from backend.app.api.market import router as market_router
from backend.app.api.news import router as news_router
from backend.app.api.predictions import router as predictions_router


app = FastAPI(
    title="NSE Prediction & Sentiment Analysis API",
    description=(
        "Decision-support backend for NSE market analytics, historical data, "
        "multi-horizon ML forecasts, TreeSHAP explainability, and news sentiment."
    ),
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(market_router)
app.include_router(predictions_router)
app.include_router(news_router)
app.include_router(data_router)


@app.get("/")
def root():
    return {
        "application": "NSE Prediction & Sentiment Analysis",
        "status": "running",
        "version": "1.1.0",
    }


@app.get("/api/health")
def health():
    return {
        "status": "healthy",
        "backend": "FastAPI",
        "application": "NSE Prediction & Sentiment Analysis",
    }
