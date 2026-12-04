from fastapi import APIRouter, HTTPException

from backend.app.services.evaluation_data import get_data_pipeline_summary

router = APIRouter(prefix="/api")


@router.get("/data/summary")
def data_summary():
    """Return data cleaning audit, integrity flags, chronological splits & feature dictionary."""
    try:
        return get_data_pipeline_summary()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
