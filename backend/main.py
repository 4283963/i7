from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Any
import time
import asyncio
from datetime import datetime

from data_generator import generate_time_series, get_factor_names, FACTOR_CONFIGS
from correlation_analyzer import analyze_time_series
from analytics.utils import fill_nan, downsample_time_series_dict
from analytics.predictor import predict_optical_attenuation, simulate_attenuation_data

app = FastAPI(
    title="光刻机时序数据分析 API",
    description="半导体晶圆厂光刻机环境因子时序关联分析系统",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalysisRequest(BaseModel):
    n_points: int = 5000
    window_size: int = 100
    step_size: int = 50
    max_lag: int = 10
    target_factor: Optional[str] = "exposure_uniformity"
    fill_nan_method: str = "hybrid"
    fill_nan_order: int = 3
    fill_nan_max_gap: int = 10
    downsample_method: str = "lttb"
    downsample_target_points: int = 2000


class PredictionRequest(BaseModel):
    target_factor: str = "exposure_uniformity"
    history_hours: int = 24
    predict_hours: int = 2
    alert_threshold: float = 3.0
    use_simulated_data: bool = True


class PredictionResponse(BaseModel):
    success: bool
    historical_values: List[float]
    historical_timestamps: List[str]
    predicted_values: List[float]
    predicted_timestamps: List[str]
    lower_bound: List[float]
    upper_bound: List[float]
    is_alert: bool
    alert_threshold: float
    alert_message: Optional[str]
    model_params: Dict[str, float]

    class Config:
        protected_namespaces = ()


app.state.alert_subscribers = set()
app.state.current_alert = None
app.state.is_monitoring = False


class FactorInfo(BaseModel):
    key: str
    name: str
    unit: str
    description: Optional[str] = None


class AnalysisResponse(BaseModel):
    success: bool
    factors: List[str]
    correlation_matrix: List[List[float]]
    sliding_correlations: Dict[str, Any]
    risk_factors: List[Dict[str, Any]]
    time_series: Dict[str, Any]
    process_time_ms: float
    data_points: int


@app.get("/")
async def root():
    return {
        "service": "光刻机时序数据分析系统",
        "version": "1.0.0",
        "status": "running"
    }


@app.get("/factors")
async def get_factors() -> List[FactorInfo]:
    return [
        FactorInfo(
            key=key,
            name=config['name'],
            unit=config['unit']
        )
        for key, config in FACTOR_CONFIGS.items()
    ]


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest) -> PredictionResponse:
    try:
        if request.use_simulated_data:
            df = simulate_attenuation_data(
                hours=request.history_hours + request.predict_hours,
                samples_per_hour=60,
                alert_threshold=request.alert_threshold
            )
        else:
            n_points = request.history_hours * 3600 * 10
            df = generate_time_series(n_points=n_points)

        result = predict_optical_attenuation(
            df,
            target_column=request.target_factor,
            history_hours=request.history_hours,
            predict_hours=request.predict_hours,
            samples_per_hour=60,
            alert_threshold=request.alert_threshold
        )

        if result.is_alert:
            app.state.current_alert = {
                "message": result.alert_message,
                "timestamp": datetime.now().isoformat(),
                "threshold": request.alert_threshold,
                "predicted_max": max(result.predicted_values)
            }
            await broadcast_alert(app.state.current_alert)

        return PredictionResponse(
            success=True,
            historical_values=result.historical_values,
            historical_timestamps=result.historical_timestamps,
            predicted_values=result.predicted_values,
            predicted_timestamps=result.predicted_timestamps,
            lower_bound=result.lower_bound,
            upper_bound=result.upper_bound,
            is_alert=result.is_alert,
            alert_threshold=result.alert_threshold,
            alert_message=result.alert_message,
            model_params=result.model_params
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


async def broadcast_alert(alert_data: Dict):
    for subscriber in list(app.state.alert_subscribers):
        try:
            await subscriber.put(alert_data)
        except Exception:
            app.state.alert_subscribers.discard(subscriber)


@app.get("/alerts/stream")
async def alert_stream():
    from fastapi import Response
    import json

    async def event_generator():
        queue = asyncio.Queue()
        app.state.alert_subscribers.add(queue)

        try:
            if app.state.current_alert:
                yield f"data: {json.dumps({'type': 'alert', 'data': app.state.current_alert})}\n\n"

            while True:
                alert = await queue.get()
                yield f"data: {json.dumps({'type': 'alert', 'data': alert})}\n\n"
        finally:
            app.state.alert_subscribers.discard(queue)

    return Response(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "Access-Control-Allow-Origin": "*",
        },
    )


@app.post("/alerts/clear")
async def clear_alert():
    app.state.current_alert = None
    return {"success": True, "message": "预警已清除"}


@app.get("/alerts/current")
async def get_current_alert():
    return {
        "has_alert": app.state.current_alert is not None,
        "alert": app.state.current_alert
    }


@app.post("/analyze", response_model=AnalysisResponse)
async def analyze(request: AnalysisRequest) -> AnalysisResponse:
    start_time = time.time()

    try:
        factors = get_factor_names()
        df = generate_time_series(n_points=request.n_points)

        analysis_result = analyze_time_series(
            df,
            factors,
            window_size=request.window_size,
            step_size=request.step_size,
            max_lag=request.max_lag,
            fill_nan_method=request.fill_nan_method,
            fill_nan_order=request.fill_nan_order,
            fill_nan_max_gap=request.fill_nan_max_gap
        )

        processed_df = analysis_result['processed_df']

        time_series_data = {
            "timestamp": processed_df["timestamp"].astype(str).tolist()
        }
        for factor in factors:
            time_series_data[factor] = processed_df[factor].tolist()

        if request.downsample_target_points > 0 and len(time_series_data.get(factors[0], [])) > request.downsample_target_points:
            time_series_data = downsample_time_series_dict(
                time_series_data,
                target_points=request.downsample_target_points,
                method=request.downsample_method
            )

        process_time = (time.time() - start_time) * 1000

        return AnalysisResponse(
            success=True,
            factors=factors,
            correlation_matrix=analysis_result['correlation_matrix'],
            sliding_correlations=analysis_result['sliding_correlations'],
            risk_factors=analysis_result['risk_factors'],
            time_series=time_series_data,
            process_time_ms=process_time,
            data_points=request.n_points
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/generate")
async def generate_data(n_points: int = 10000):
    df = generate_time_series(n_points=n_points)
    return {
        "n_points": len(df),
        "factors": get_factor_names(),
        "data": df.to_dict(orient="records")
    }


@app.get("/health")
async def health_check():
    return {"status": "healthy"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
