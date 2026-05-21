import numpy as np
import pandas as pd
from typing import Tuple, List, Dict, Optional
from dataclasses import dataclass

try:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False


@dataclass
class PredictionResult:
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


class HoltWintersPredictor:
    """
    Holt-Winters 指数平滑时序预测器
    用于预测光路衰减趋势
    """

    def __init__(
        self,
        seasonal_periods: int = 24,
        trend: str = 'add',
        seasonal: str = 'add',
        damped_trend: bool = False
    ):
        self.seasonal_periods = seasonal_periods
        self.trend = trend
        self.seasonal = seasonal
        self.damped_trend = damped_trend
        self.model = None
        self.fitted_model = None

    def fit(self, data: pd.Series) -> None:
        """
        训练 Holt-Winters 模型

        参数:
            data: 历史时序数据
        """
        if HAS_STATSMODELS:
            try:
                self.model = ExponentialSmoothing(
                    data,
                    trend=self.trend,
                    seasonal=self.seasonal,
                    seasonal_periods=self.seasonal_periods,
                    damped_trend=self.damped_trend,
                    initialization_method='estimated'
                )
                self.fitted_model = self.model.fit(optimized=True)
                return
            except Exception as e:
                print(f"Holt-Winters statsmodels 训练失败，使用回退方案: {e}")

        self._fit_simple(data)

    def _fit_simple(self, data: pd.Series) -> None:
        """
        简单的指数平滑回退方案
        """
        alpha = 0.3
        beta = 0.1
        gamma = 0.1

        n = len(data)
        self.level = data.iloc[0]
        self.trend_val = (data.iloc[-1] - data.iloc[0]) / max(n - 1, 1)

        if n >= self.seasonal_periods:
            n_seasons = n // self.seasonal_periods
            self.seasonal = []
            for i in range(self.seasonal_periods):
                season_vals = [data.iloc[j * self.seasonal_periods + i] for j in range(n_seasons)]
                self.seasonal.append(np.mean(season_vals) - np.mean(data))
        else:
            self.seasonal = [0] * self.seasonal_periods

        self.fitted_model = None

    def predict(
        self,
        steps: int,
        data: Optional[pd.Series] = None,
        confidence_level: float = 0.95
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        预测未来 steps 个时间点的值

        参数:
            steps: 预测步数
            data: 可选的最新数据用于更新模型
            confidence_level: 置信水平

        返回:
            (预测值, 下界, 上界)
        """
        if self.fitted_model is not None:
            try:
                forecast = self.fitted_model.forecast(steps)
                predictions = forecast.values

                residuals = self.fitted_model.resid
                std_error = np.std(residuals.dropna())

                z_score = 1.96 if confidence_level == 0.95 else 1.645
                margin = z_score * std_error * np.sqrt(np.arange(1, steps + 1))

                lower_bound = predictions - margin
                upper_bound = predictions + margin

                return predictions, lower_bound, upper_bound
            except Exception as e:
                print(f"Holt-Winters 预测失败: {e}")

        return self._predict_simple(steps)

    def _predict_simple(self, steps: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        简单线性预测回退方案
        """
        predictions = np.zeros(steps)
        for i in range(steps):
            season_idx = i % self.seasonal_periods
            predictions[i] = self.level + (i + 1) * self.trend_val + self.seasonal[season_idx]

        std_error = 5.0
        margin = std_error * np.sqrt(np.arange(1, steps + 1))
        lower_bound = predictions - margin
        upper_bound = predictions + margin

        return predictions, lower_bound, upper_bound


def predict_optical_attenuation(
    historical_data: pd.DataFrame,
    target_column: str = 'exposure_uniformity',
    timestamp_column: str = 'timestamp',
    history_hours: int = 24,
    predict_hours: int = 2,
    samples_per_hour: int = 3600,
    alert_threshold: float = 3.0
) -> PredictionResult:
    """
    预测光路衰减趋势

    参数:
        historical_data: 历史数据 DataFrame
        target_column: 目标列名（光路衰减相关指标）
        timestamp_column: 时间戳列名
        history_hours: 使用过去多少小时的数据
        predict_hours: 预测未来多少小时
        samples_per_hour: 每小时采样点数
        alert_threshold: 安全临界点

    返回:
        PredictionResult 包含历史数据、预测数据和预警信息
    """
    history_points = min(len(historical_data), history_hours * samples_per_hour)
    df = historical_data.iloc[-history_points:].copy()

    target_series = df[target_column]
    timestamps = df[timestamp_column]

    seasonal_periods = min(24, max(4, history_points // 100))

    predictor = HoltWintersPredictor(
        seasonal_periods=seasonal_periods,
        trend='add',
        seasonal='add'
    )
    predictor.fit(target_series)

    predict_steps = predict_hours * samples_per_hour
    predictions, lower_bound, upper_bound = predictor.predict(predict_steps)

    last_timestamp = pd.Timestamp(timestamps.iloc[-1])
    freq = pd.Timedelta(milliseconds=100)
    predicted_timestamps = [
        (last_timestamp + freq * (i + 1)).isoformat()
        for i in range(predict_steps)
    ]

    max_predicted = np.max(predictions)
    is_alert = max_predicted > alert_threshold
    alert_message = None

    if is_alert:
        exceed_amount = max_predicted - alert_threshold
        alert_message = f"⚠️ 预测未来 {predict_hours} 小时内 {target_column} 将超过安全阈值 {alert_threshold}，最高达 {max_predicted:.2f}，超出 {exceed_amount:.2f}"

    model_params = {}
    if predictor.fitted_model is not None:
        model_params = {
            'smoothing_level': predictor.fitted_model.params.get('smoothing_level', 0.0),
            'smoothing_trend': predictor.fitted_model.params.get('smoothing_trend', 0.0),
            'smoothing_seasonal': predictor.fitted_model.params.get('smoothing_seasonal', 0.0),
            'aic': predictor.fitted_model.aic
        }

    return PredictionResult(
        historical_values=target_series.tolist(),
        historical_timestamps=timestamps.astype(str).tolist(),
        predicted_values=predictions.tolist(),
        predicted_timestamps=predicted_timestamps,
        lower_bound=lower_bound.tolist(),
        upper_bound=upper_bound.tolist(),
        is_alert=is_alert,
        alert_threshold=alert_threshold,
        alert_message=alert_message,
        model_params=model_params
    )


def simulate_attenuation_data(
    hours: int = 26,
    samples_per_hour: int = 360,
    base_value: float = 1.2,
    alert_threshold: float = 3.0,
    seed: Optional[int] = None
) -> pd.DataFrame:
    """
    模拟光路衰减时序数据（用于测试）

    参数:
        hours: 总小时数
        samples_per_hour: 每小时采样点数
        base_value: 基础值
        alert_threshold: 预警阈值
        seed: 随机种子

    返回:
        包含时序数据的 DataFrame
    """
    if seed is not None:
        np.random.seed(seed)

    total_samples = hours * samples_per_hour
    freq_ms = 3600000 // samples_per_hour

    base_time = pd.Timestamp.now() - pd.Timedelta(hours=2)
    timestamps = [
        base_time + pd.Timedelta(milliseconds=i * freq_ms)
        for i in range(total_samples)
    ]

    time = np.linspace(0, hours, total_samples)
    trend = 0.15 * time + 0.08 * np.sin(2 * np.pi * time / 6)
    noise = np.random.normal(0, 0.2, total_samples)
    values = base_value + trend + noise

    decay_start = int(0.7 * total_samples)
    values[decay_start:] += np.linspace(0, alert_threshold + 1.0, total_samples - decay_start)

    df = pd.DataFrame({
        'timestamp': timestamps,
        'exposure_uniformity': values,
        'laser_power': 850 - 5 * values + np.random.normal(0, 10, total_samples),
        'lens_temp': 24.5 + 2 * values + np.random.normal(0, 0.5, total_samples)
    })

    return df
