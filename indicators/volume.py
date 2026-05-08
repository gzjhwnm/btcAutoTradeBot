"""
indicators.volume - 量价类技术指标

包含成交量EMA、OBV能量潮、VWAP、量价背离等指标。
所有函数输入 pd.DataFrame（含 OHLCV 列），返回原 df + 新增指标列。
"""

import numpy as np
import pandas as pd


def volume_ema(df: pd.DataFrame, period: int = 20) -> pd.DataFrame:
    """成交量 EMA 及量比。

    Args:
        df: 含 'volume' 列的 DataFrame
        period: EMA 周期

    Returns:
        DataFrame，新增列: vol_ema, vol_ratio
            vol_ratio: 当前成交量 / vol_ema
    """
    df = df.copy()
    df["vol_ema"] = df["volume"].ewm(span=period, adjust=False).mean()
    df["vol_ratio"] = df["volume"] / df["vol_ema"].replace(0, np.nan)
    return df


def obv(df: pd.DataFrame) -> pd.DataFrame:
    """OBV 能量潮指标（On-Balance Volume）。

    Args:
        df: 含 'close', 'volume' 列的 DataFrame

    Returns:
        DataFrame，新增列: obv, obv_ema
    """
    df = df.copy()
    direction = np.sign(df["close"].diff())
    direction.iloc[0] = 0
    df["obv"] = (direction * df["volume"]).cumsum()
    df["obv_ema"] = df["obv"].ewm(span=20, adjust=False).mean()
    return df


def vwap(df: pd.DataFrame) -> pd.DataFrame:
    """VWAP 成交量加权平均价（日内累计）。

    注意: VWAP 通常用于日内交易，假设 DataFrame 按时间升序排列。

    Args:
        df: 含 'high', 'low', 'close', 'volume' 列的 DataFrame

    Returns:
        DataFrame，新增列: vwap
    """
    df = df.copy()
    typical_price = (df["high"] + df["low"] + df["close"]) / 3
    cumulative_tp_vol = (typical_price * df["volume"]).cumsum()
    cumulative_vol = df["volume"].cumsum()
    df["vwap"] = cumulative_tp_vol / cumulative_vol.replace(0, np.nan)
    return df


def volume_profile_signal(df: pd.DataFrame) -> pd.DataFrame:
    """量价背离信号。

    检测成交量与价格的背离关系:
    - 量增价涨 (1): 成交量放大且价格上涨 → 多头信号
    - 量增价跌 (-1): 成交量放大且价格下跌 → 空头信号
    - 无背离 (0): 量价同步或成交量正常

    Args:
        df: 含 'close', 'volume' 列的 DataFrame

    Returns:
        DataFrame，新增列: vol_price_div
            1=量增价涨, -1=量增价跌, 0=无
    """
    df = df.copy()
    if "vol_ema" not in df.columns:
        df = volume_ema(df)

    vol_ratio = df["vol_ratio"]
    price_change = df["close"].pct_change()

    signal = pd.Series(0, index=df.index, dtype=float)
    # 量增（成交量 > EMA的1.2倍）
    high_vol = vol_ratio > 1.2
    signal[high_vol & (price_change > 0)] = 1.0   # 量增价涨
    signal[high_vol & (price_change < 0)] = -1.0   # 量增价跌

    df["vol_price_div"] = signal
    return df
