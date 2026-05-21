import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import List, Dict, Tuple


FACTOR_CONFIGS = {
    'laser_power': {
        'name': '激光器功率',
        'base': 850.0,
        'noise': 15.0,
        'trend_strength': 0.3,
        'unit': 'mW'
    },
    'lens_temp': {
        'name': '透镜温度',
        'base': 24.5,
        'noise': 0.8,
        'trend_strength': 0.6,
        'unit': '°C'
    },
    'chamber_pressure': {
        'name': '腔体气压',
        'base': 1013.25,
        'noise': 2.5,
        'trend_strength': 0.4,
        'unit': 'hPa'
    },
    'exposure_uniformity': {
        'name': '曝光不均匀度',
        'base': 1.2,
        'noise': 0.3,
        'trend_strength': 0.8,
        'unit': '%'
    },
    'mirror_alignment': {
        'name': '反射镜校准',
        'base': 0.0,
        'noise': 0.05,
        'trend_strength': 0.5,
        'unit': 'μm'
    },
    'air_flow': {
        'name': '气流速度',
        'base': 2.5,
        'noise': 0.4,
        'trend_strength': 0.3,
        'unit': 'm/s'
    }
}

DEPENDENCY_PATTERNS = {
    ('lens_temp', 'laser_power'): {'lag': 3, 'strength': 0.7},
    ('exposure_uniformity', 'lens_temp'): {'lag': 5, 'strength': 0.8},
    ('exposure_uniformity', 'chamber_pressure'): {'lag': 2, 'strength': 0.5},
    ('mirror_alignment', 'chamber_pressure'): {'lag': 4, 'strength': 0.6},
    ('air_flow', 'lens_temp'): {'lag': 1, 'strength': -0.4},
}


def generate_time_series(
    n_points: int = 10000,
    freq: str = '100ms',
    inject_anomalies: bool = True,
    seed: int = None
) -> pd.DataFrame:
    if seed is not None:
        np.random.seed(seed)

    base_time = datetime(2024, 1, 1, 8, 0, 0)
    timestamps = [base_time + timedelta(milliseconds=i * 100) for i in range(n_points)]

    data = {'timestamp': timestamps}
    raw_signals = {}

    for factor, config in FACTOR_CONFIGS.items():
        noise = np.random.normal(0, config['noise'], n_points)
        trend = np.cumsum(np.random.normal(0, config['trend_strength'] * 0.01, n_points))
        seasonal = 2 * np.sin(np.linspace(0, 4 * np.pi, n_points)) * config['noise'] * 0.3

        raw_signal = config['base'] + noise + trend + seasonal
        raw_signals[factor] = raw_signal

    for (target, source), pattern in DEPENDENCY_PATTERNS.items():
        lag = pattern['lag']
        strength = pattern['strength']
        if lag < n_points:
            source_signal = raw_signals[source]
            lagged = np.concatenate([np.zeros(lag), source_signal[:-lag]])
            raw_signals[target] += strength * (lagged - np.mean(lagged))

    if inject_anomalies:
        raw_signals = _inject_anomalies(raw_signals, n_points)

    for factor in FACTOR_CONFIGS:
        data[factor] = raw_signals[factor]

    df = pd.DataFrame(data)
    return df


def _inject_anomalies(signals: Dict[str, np.ndarray], n_points: int) -> Dict[str, np.ndarray]:
    anomaly_start = n_points // 3
    anomaly_end = anomaly_start + n_points // 6

    signals['lens_temp'][anomaly_start:anomaly_end] += np.linspace(0, 5, anomaly_end - anomaly_start)
    signals['laser_power'][anomaly_start:anomaly_end] -= np.linspace(0, 30, anomaly_end - anomaly_start)
    signals['exposure_uniformity'][anomaly_start:anomaly_end] += np.linspace(0, 2.5, anomaly_end - anomaly_start)

    drift_start = 2 * n_points // 3
    signals['mirror_alignment'][drift_start:] += np.linspace(0, 0.3, n_points - drift_start)
    signals['exposure_uniformity'][drift_start:] += np.linspace(0, 1.5, n_points - drift_start)

    return signals


def get_factor_names() -> List[str]:
    return list(FACTOR_CONFIGS.keys())


def get_factor_info(factor: str) -> Dict:
    return FACTOR_CONFIGS.get(factor, {})
