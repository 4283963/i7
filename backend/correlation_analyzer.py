import numpy as np
import pandas as pd
from scipy.signal import correlate
from scipy.stats import pearsonr
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass

from analytics.utils import fill_nan


@dataclass
class CorrelationResult:
    factor1: str
    factor2: str
    correlation: float
    lag: int
    p_value: float
    window_start: int
    window_end: int


@dataclass
class RiskFactor:
    factor: str
    impact: float
    p_value: float
    correlated_with: List[str]


class CrossCorrelationAnalyzer:
    def __init__(
        self,
        df: pd.DataFrame,
        factors: List[str],
        fill_nan_method: str = 'hybrid',
        fill_nan_order: int = 3,
        fill_nan_max_gap: int = 10
    ):
        self.df = fill_nan(df, method=fill_nan_method, order=fill_nan_order, max_gap=fill_nan_max_gap)
        self.factors = factors
        self.n_points = len(self.df)

    def compute_correlation_matrix(self) -> np.ndarray:
        n = len(self.factors)
        corr_matrix = np.zeros((n, n))

        for i in range(n):
            for j in range(n):
                if i == j:
                    corr_matrix[i, j] = 1.0
                else:
                    x = self.df[self.factors[i]].values
                    y = self.df[self.factors[j]].values
                    corr, _ = pearsonr(x, y)
                    corr_matrix[i, j] = corr

        return corr_matrix

    def sliding_window_correlation(
        self,
        window_size: int = 100,
        step_size: int = 50,
        max_lag: int = 10
    ) -> Tuple[List[int], List[Dict[str, float]]]:
        windows = []
        correlations = []

        n = self.n_points
        start = 0

        while start + window_size <= n:
            end = start + window_size
            window_corr = {}

            for i, f1 in enumerate(self.factors):
                for j, f2 in enumerate(self.factors):
                    if i >= j:
                        continue

                    x = self.df[f1].iloc[start:end].values
                    y = self.df[f2].iloc[start:end].values

                    max_corr, best_lag = self._cross_correlate(x, y, max_lag)
                    pair_key = f"{f1}_{f2}"
                    window_corr[pair_key] = float(max_corr)
                    window_corr[f"{pair_key}_lag"] = int(best_lag)

            windows.append(start)
            correlations.append(window_corr)
            start += step_size

        return windows, correlations

    def _cross_correlate(
        self,
        x: np.ndarray,
        y: np.ndarray,
        max_lag: int
    ) -> Tuple[float, int]:
        x_norm = (x - np.mean(x)) / (np.std(x) * len(x))
        y_norm = (y - np.mean(y)) / np.std(y)

        corr = correlate(x_norm, y_norm, mode='full')
        mid = len(corr) // 2

        lag_range = range(-max_lag, max_lag + 1)
        corr_values = [corr[mid + lag] for lag in lag_range]

        max_idx = np.argmax(np.abs(corr_values))
        max_corr = corr_values[max_idx]
        best_lag = lag_range[max_idx]

        return max_corr, best_lag

    def detect_risk_factors(
        self,
        target_factor: str = 'exposure_uniformity',
        threshold: float = 0.6
    ) -> List[RiskFactor]:
        risk_factors = []
        target_idx = self.factors.index(target_factor)

        corr_matrix = self.compute_correlation_matrix()

        for i, factor in enumerate(self.factors):
            if factor == target_factor:
                continue

            corr = corr_matrix[target_idx, i]
            x = self.df[factor].values
            y = self.df[target_factor].values
            _, p_value = pearsonr(x, y)

            if abs(corr) >= threshold and p_value < 0.05:
                correlated_with = []
                for j, f2 in enumerate(self.factors):
                    if i != j and abs(corr_matrix[i, j]) >= 0.5:
                        correlated_with.append(f2)

                risk_factors.append(RiskFactor(
                    factor=factor,
                    impact=abs(corr),
                    p_value=p_value,
                    correlated_with=correlated_with
                ))

        risk_factors.sort(key=lambda r: r.impact, reverse=True)
        return risk_factors

    def rolling_correlation_series(
        self,
        factor1: str,
        factor2: str,
        window_size: int = 100
    ) -> np.ndarray:
        x = self.df[factor1].values
        y = self.df[factor2].values

        rolling_corr = np.zeros(self.n_points)
        rolling_corr[:window_size] = np.nan

        for i in range(window_size, self.n_points):
            x_window = x[i - window_size:i]
            y_window = y[i - window_size:i]
            corr, _ = pearsonr(x_window, y_window)
            rolling_corr[i] = corr

        return rolling_corr


def analyze_time_series(
    df: pd.DataFrame,
    factors: List[str],
    window_size: int = 100,
    step_size: int = 50,
    max_lag: int = 10,
    fill_nan_method: str = 'hybrid',
    fill_nan_order: int = 3,
    fill_nan_max_gap: int = 10
) -> Dict:
    analyzer = CrossCorrelationAnalyzer(
        df,
        factors,
        fill_nan_method=fill_nan_method,
        fill_nan_order=fill_nan_order,
        fill_nan_max_gap=fill_nan_max_gap
    )

    corr_matrix = analyzer.compute_correlation_matrix()
    windows, correlations = analyzer.sliding_window_correlation(window_size, step_size, max_lag)
    risk_factors = analyzer.detect_risk_factors()

    return {
        'correlation_matrix': corr_matrix.tolist(),
        'sliding_correlations': {
            'windows': windows,
            'correlations': correlations
        },
        'risk_factors': [
            {
                'factor': rf.factor,
                'impact': rf.impact,
                'p_value': rf.p_value,
                'correlated_with': rf.correlated_with
            }
            for rf in risk_factors
        ],
        'processed_df': analyzer.df
    }
