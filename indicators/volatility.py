"""
indicators.volatility - 波动率类技术指标

包含 ATR、布林带、Keltner通道、Squeeze挤压、波动率状态等指标。
所有函数输入 pd.DataFrame（含 OHLCV 列），返回原 df + 新增指标列。
"""

import numpy as np
import pandas as pd


def atr(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """ATR 平均真实波幅。

    Args:
        df: 含 'high', 'low', 'close' 列的 DataFrame
        period: ATR 周期

    Returns:
        DataFrame，新增列: atr
    """
    df = df.copy()
    high = df["high"]
    low = df["low"]
    close = df["close"]

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    df["atr"] = tr.rolling(period).mean()
    return df


def bollinger_bands(
    df: pd.DataFrame,
    period: int = 20,
    std_dev: float = 2.0,
) -> pd.DataFrame:
    """布林带（Bollinger Bands）。

    Args:
        df: 含 'close' 列的 DataFrame
        period: 均线周期
        std_dev: 标准差倍数

    Returns:
        DataFrame，新增列: bb_upper, bb_middle, bb_lower, bb_width, bb_pctb
            bb_width: 带宽 = (upper - lower) / middle
            bb_pctb: 价格在带中的位置 0~1 (0=下轨, 1=上轨)
    """
    df = df.copy()
    df["bb_middle"] = df["close"].rolling(period).mean()
    bb_std = df["close"].rolling(period).std()
    df["bb_upper"] = df["bb_middle"] + std_dev * bb_std
    df["bb_lower"] = df["bb_middle"] - std_dev * bb_std
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / df["bb_middle"]
    df["bb_pctb"] = (df["close"] - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"])
    return df


def keltner_channel(
    df: pd.DataFrame,
    period: int = 20,
    multiplier: float = 1.5,
) -> pd.DataFrame:
    """Keltner 通道。

    基于EMA和ATR的通道指标。

    Args:
        df: 含 'high', 'low', 'close' 列的 DataFrame
        period: EMA 和 ATR 周期
        multiplier: ATR 乘数

    Returns:
        DataFrame，新增列: kc_upper, kc_middle, kc_lower
    """
    df = df.copy()
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # EMA 中轨
    df["kc_middle"] = close.ewm(span=period, adjust=False).mean()

    # ATR
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr_val = tr.rolling(period).mean()

    df["kc_upper"] = df["kc_middle"] + multiplier * atr_val
    df["kc_lower"] = df["kc_middle"] - multiplier * atr_val
    return df


def squeeze(
    df: pd.DataFrame,
    bb_period: int = 20,
    bb_mult: float = 2.0,
    kc_period: int = 20,
    kc_mult: float = 1.5,
) -> pd.DataFrame:
    """布林带与Keltner通道挤压检测（Squeeze）。

    当布林带完全在 Keltner 通道内部时，表示波动率被压缩，
    可能即将出现大幅波动（突破方向待定）。

    Args:
        df: 含 'high', 'low', 'close' 列的 DataFrame
        bb_period: 布林带周期
        bb_mult: 布林带标准差倍数
        kc_period: Keltner 通道周期
        kc_mult: Keltner 通道 ATR 倍数

    Returns:
        DataFrame，新增列: squeeze (bool, True=在挤压中)
    """
    df = df.copy()
    df = bollinger_bands(df, period=bb_period, std_dev=bb_mult)
    df = keltner_channel(df, period=kc_period, multiplier=kc_mult)

    # 挤压条件: 布林带在 Keltner 通道内
    df["squeeze"] = (df["bb_lower"] > df["kc_lower"]) & (df["bb_upper"] < df["kc_upper"])
    return df


def volatility_regime(df: pd.DataFrame, period: int = 50) -> pd.DataFrame:
    """波动率状态判断。

    基于 ATR 与历史 ATR 均值的比较，判断当前波动率状态。

    Args:
        df: 含 'high', 'low', 'close' 列的 DataFrame
        period: 波动率回看周期

    Returns:
        DataFrame，新增列: vol_regime
            1 = 高波动, 0 = 正常, -1 = 低波动
    """
    df = df.copy()
    df = atr(df, period=14)  # 使用14期ATR

    atr_val = df["atr"]
    atr_mean = atr_val.rolling(period).mean()
    atr_std = atr_val.rolling(period).std()

    regime = pd.Series(0, index=df.index, dtype=float)
    regime[atr_val > atr_mean + atr_std] = 1.0    # 高波动
    regime[atr_val < atr_mean - atr_std] = -1.0   # 低波动

    df["vol_regime"] = regime
    return df
