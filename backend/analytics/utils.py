import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional, Union
from scipy.interpolate import lagrange


def fill_nan(
    df: pd.DataFrame,
    method: str = 'hybrid',
    order: int = 3,
    max_gap: int = 10
) -> pd.DataFrame:
    """
    填充 DataFrame 中的 NaN 值

    参数:
        df: 输入 DataFrame
        method: 填充方法
            - 'hybrid': 混合方法，小间隙用邻近值，大间隙用拉格朗日插值
            - 'lagrange': 拉格朗日插值
            - 'nearest': 邻近值填充
            - 'linear': 线性插值
        order: 拉格朗日插值阶数
        max_gap: 混合方法中，判定为大间隙的阈值

    返回:
        填充后的 DataFrame
    """
    df_filled = df.copy()

    for col in df_filled.columns:
        if df_filled[col].dtype not in [np.float64, np.int64, float, int]:
            continue

        if df_filled[col].isna().sum() == 0:
            continue

        if method == 'nearest':
            df_filled[col] = _fill_nearest(df_filled[col])
        elif method == 'linear':
            df_filled[col] = _fill_linear(df_filled[col])
        elif method == 'lagrange':
            df_filled[col] = _fill_lagrange(df_filled[col], order)
        elif method == 'hybrid':
            df_filled[col] = _fill_hybrid(df_filled[col], order, max_gap)
        else:
            raise ValueError(f"未知的填充方法: {method}")

        df_filled[col] = df_filled[col].ffill().bfill()

    return df_filled


def _fill_nearest(series: pd.Series) -> pd.Series:
    """邻近值填充"""
    return series.interpolate(method='nearest')


def _fill_linear(series: pd.Series) -> pd.Series:
    """线性插值填充"""
    return series.interpolate(method='linear')


def _fill_lagrange(series: pd.Series, order: int = 3) -> pd.Series:
    """拉格朗日插值填充"""
    series_filled = series.copy()
    x = np.arange(len(series))

    mask = ~series.isna()
    x_known = x[mask]
    y_known = series[mask].values

    if len(x_known) <= order:
        return series.interpolate(method='linear')

    try:
        for i in x[~mask]:
            left = max(0, i - order // 2)
            right = min(len(series) - 1, i + order // 2)

            window_mask = (x_known >= left) & (x_known <= right)
            x_window = x_known[window_mask]
            y_window = y_known[window_mask]

            if len(x_window) >= 2:
                poly = lagrange(x_window, y_window)
                series_filled.iloc[i] = float(poly(i))
            else:
                series_filled.iloc[i] = np.nan
    except Exception:
        return series.interpolate(method='linear')

    return series_filled


def _fill_hybrid(series: pd.Series, order: int = 3, max_gap: int = 10) -> pd.Series:
    """
    混合填充方法：
    - 小间隙（<= max_gap）: 使用邻近值
    - 大间隙（> max_gap）: 使用拉格朗日插值
    """
    series_filled = series.copy()

    is_na = series.isna().values
    gaps = []
    current_gap_start = None

    for i, na in enumerate(is_na):
        if na and current_gap_start is None:
            current_gap_start = i
        elif not na and current_gap_start is not None:
            gaps.append((current_gap_start, i - 1))
            current_gap_start = None

    if current_gap_start is not None:
        gaps.append((current_gap_start, len(is_na) - 1))

    for start, end in gaps:
        gap_length = end - start + 1
        if gap_length <= max_gap:
            series_filled.iloc[start:end + 1] = series_filled.iloc[start:end + 1].interpolate(method='nearest')
        else:
            series_filled.iloc[start:end + 1] = _fill_lagrange(series_filled, order).iloc[start:end + 1]

    return series_filled


def downsample_data(
    data: Union[np.ndarray, List[float], pd.Series],
    target_points: int = 2000,
    method: str = 'lttb'
) -> Tuple[np.ndarray, np.ndarray]:
    """
    数据降采样

    参数:
        data: 输入数据
        target_points: 目标数据点数
        method: 降采样方法
            - 'lttb': Largest-Triangle-Three-Buckets 算法
            - 'mean': 均值降采样
            - 'max': 最大值降采样
            - 'min': 最小值降采样

    返回:
        (采样后的索引, 采样后的值)
    """
    if isinstance(data, pd.Series):
        values = data.values
    elif isinstance(data, list):
        values = np.array(data)
    else:
        values = data

    n = len(values)

    if n <= target_points:
        return np.arange(n), values

    x = np.arange(n)

    if method == 'lttb':
        return _lttb_downsample(x, values, target_points)
    elif method == 'mean':
        return _mean_downsample(x, values, target_points)
    elif method == 'max':
        return _aggregate_downsample(x, values, target_points, agg='max')
    elif method == 'min':
        return _aggregate_downsample(x, values, target_points, agg='min')
    else:
        raise ValueError(f"未知的降采样方法: {method}")


def _lttb_downsample(x: np.ndarray, y: np.ndarray, threshold: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Largest-Triangle-Three-Buckets 降采样算法
    保留数据的视觉特征，适合时序数据可视化
    """
    n = len(y)
    if threshold >= n or threshold <= 2:
        return x, y

    sampled_x = np.zeros(threshold)
    sampled_y = np.zeros(threshold)

    sampled_x[0] = x[0]
    sampled_y[0] = y[0]

    bucket_size = (n - 2) / (threshold - 2)
    a = 0

    for i in range(threshold - 2):
        avg_range_start = int(i * bucket_size) + 1
        avg_range_end = int((i + 1) * bucket_size) + 1

        if avg_range_end > n - 1:
            avg_range_end = n - 1

        avg_range_length = avg_range_end - avg_range_start

        avg_x = 0
        avg_y = 0
        for j in range(avg_range_start, avg_range_end):
            avg_x += x[j]
            avg_y += y[j]
        avg_x /= avg_range_length
        avg_y /= avg_range_length

        range_offs = int((i - 1) * bucket_size) + 1
        range_to = int(i * bucket_size) + 1

        if range_to > n - 1:
            range_to = n - 1

        point_a_x = x[a]
        point_a_y = y[a]

        max_area = -1
        next_a = range_offs

        for j in range(range_offs, range_to):
            area = abs(
                (point_a_x - avg_x) * (y[j] - point_a_y) -
                (point_a_x - x[j]) * (avg_y - point_a_y)
            ) * 0.5

            if area > max_area:
                max_area = area
                next_a = j

        sampled_x[i + 1] = x[next_a]
        sampled_y[i + 1] = y[next_a]
        a = next_a

    sampled_x[threshold - 1] = x[n - 1]
    sampled_y[threshold - 1] = y[n - 1]

    return sampled_x.astype(int), sampled_y


def _mean_downsample(x: np.ndarray, y: np.ndarray, target_points: int) -> Tuple[np.ndarray, np.ndarray]:
    """均值降采样"""
    n = len(y)
    bucket_size = n / target_points

    sampled_x = []
    sampled_y = []

    for i in range(target_points):
        start = int(i * bucket_size)
        end = int((i + 1) * bucket_size)
        if start == end:
            end = start + 1
        if end > n:
            end = n

        bucket_y = y[start:end]
        sampled_y.append(np.mean(bucket_y))
        sampled_x.append(start + (end - start) // 2)

    return np.array(sampled_x).astype(int), np.array(sampled_y)


def _aggregate_downsample(
    x: np.ndarray,
    y: np.ndarray,
    target_points: int,
    agg: str = 'max'
) -> Tuple[np.ndarray, np.ndarray]:
    """聚合降采样（max/min）"""
    n = len(y)
    bucket_size = n / target_points

    sampled_x = []
    sampled_y = []

    for i in range(target_points):
        start = int(i * bucket_size)
        end = int((i + 1) * bucket_size)
        if start == end:
            end = start + 1
        if end > n:
            end = n

        bucket_y = y[start:end]
        bucket_x = x[start:end]

        if agg == 'max':
            idx = np.argmax(bucket_y)
        elif agg == 'min':
            idx = np.argmin(bucket_y)
        else:
            idx = 0

        sampled_y.append(bucket_y[idx])
        sampled_x.append(bucket_x[idx])

    return np.array(sampled_x).astype(int), np.array(sampled_y)


def downsample_dataframe(
    df: pd.DataFrame,
    target_points: int = 2000,
    method: str = 'lttb',
    exclude_cols: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    对整个 DataFrame 进行降采样

    参数:
        df: 输入 DataFrame
        target_points: 目标数据点数
        method: 降采样方法
        exclude_cols: 不需要降采样的列名列表

    返回:
        降采样后的 DataFrame
    """
    if len(df) <= target_points:
        return df

    exclude_cols = exclude_cols or []
    result = pd.DataFrame()

    first_col = True
    for col in df.columns:
        if col in exclude_cols or df[col].dtype not in [np.float64, np.int64, float, int]:
            _, sampled_indices = downsample_data(df.iloc[:, 0].values, target_points, method)
            result[col] = df[col].iloc[sampled_indices].values if first_col else df[col].iloc[sampled_indices].values
            first_col = False
            continue

        sampled_indices, sampled_values = downsample_data(df[col].values, target_points, method)
        result[col] = sampled_values

    return result


def downsample_time_series_dict(
    time_series: Dict[str, List[float]],
    target_points: int = 2000,
    method: str = 'lttb'
) -> Dict[str, List[float]]:
    """
    对时序字典数据进行降采样

    参数:
        time_series: 时序数据字典 {factor: [values]}
        target_points: 目标数据点数
        method: 降采样方法

    返回:
        降采样后的时序数据字典
    """
    result = {}
    reference_key = None

    for key in time_series.keys():
        if key != 'timestamp':
            reference_key = key
            break

    if reference_key is None:
        return time_series

    reference_data = time_series[reference_key]
    n = len(reference_data)

    if n <= target_points:
        return time_series

    sampled_indices, _ = downsample_data(np.array(reference_data), target_points, method)

    for key, values in time_series.items():
        if key == 'timestamp':
            result[key] = [values[i] for i in sampled_indices]
        else:
            _, sampled_values = downsample_data(np.array(values), target_points, method)
            result[key] = sampled_values.tolist()

    return result
