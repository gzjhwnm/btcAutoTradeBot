"""
indicators.momentum - 动量类技术指标

包含 RSI、RSI背离、Stochastic RSI、CCI 等动量/震荡类指标。
所有函数输入 pd.DataFrame（含 OHLCV 列），返回原 df + 新增指标列。
"""

import numpy as np
import pandas as pd


def rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """RSI 相对强弱指数。

    使用 Wilder's Smoothing (EMA) 方法计算。

    Args:
        df: 含 'close' 列的 DataFrame
        period: RSI 周期

    Returns:
        DataFrame，新增列: rsi
    """
    df = df.copy()
    delta = df["close"].diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta.where(delta < 0, 0.0))

    # Wilder's smoothing via EMA (alpha = 1/period)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss
    df["rsi"] = 100 - (100 / (1 + rs))
    return df


def rsi_divergence(
    df: pd.DataFrame,
    period: int = 14,
    lookback: int = 20,
) -> pd.DataFrame:
    """RSI 背离检测。

    在 lookback 窗口内检测价格与 RSI 的顶背离和底背离。
    - 底背离（看多）: 价格创新低但 RSI 未创新低
    - 顶背离（看空）: 价格创新高但 RSI 未创新高

    Args:
        df: 含 'close' 列的 DataFrame（应已包含 rsi 列，否则自动计算）
        period: RSI 周期
        lookback: 回看窗口

    Returns:
        DataFrame，新增列: rsi_bullish_div (bool), rsi_bearish_div (bool)
    """
    df = df.copy()
    if "rsi" not in df.columns:
        df = rsi(df, period)

    df["rsi_bullish_div"] = False
    df["rsi_bearish_div"] = False

    close = df["close"]
    rsi_val = df["rsi"]

    for i in range(lookback, len(df)):
        window_close = close.iloc[i - lookback : i + 1]
        window_rsi = rsi_val.iloc[i - lookback : i + 1]

        min_close_idx = window_close.idxmin()
        max_close_idx = window_close.idxmax()

        # 底背离: 当前价格接近窗口最低点，但 RSI 高于窗口最低价格处的 RSI
        if window_close.iloc[-1] <= window_close.iloc[-2]:  # 价格在下降
            min_rsi_in_window = window_rsi.loc[min_close_idx]
            current_rsi = window_rsi.iloc[-1]
            if current_rsi > min_rsi_in_window and window_close.iloc[-1] <= window_close.loc[min_close_idx]:
                df.loc[df.index[i], "rsi_bullish_div"] = True

        # 顶背离: 当前价格接近窗口最高点，但 RSI 低于窗口最高价格处的 RSI
        if window_close.iloc[-1] >= window_close.iloc[-2]:  # 价格在上升
            max_rsi_in_window = window_rsi.loc[max_close_idx]
            current_rsi = window_rsi.iloc[-1]
            if current_rsi < max_rsi_in_window and window_close.iloc[-1] >= window_close.loc[max_close_idx]:
                df.loc[df.index[i], "rsi_bearish_div"] = True

    return df


def stochastic_rsi(
    df: pd.DataFrame,
    rsi_period: int = 14,
    stoch_period: int = 14,
    k_period: int = 3,
    d_period: int = 3,
) -> pd.DataFrame:
    """Stochastic RSI。

    将 RSI 值进行 Stochastic 处理，产生更灵敏的超买超卖信号。

    Args:
        df: 含 'close' 列的 DataFrame
        rsi_period: RSI 计算周期
        stoch_period: Stochastic 回看周期
        k_period: %K 平滑周期
        d_period: %D 平滑周期

    Returns:
        DataFrame，新增列: stoch_rsi_k, stoch_rsi_d
    """
    df = df.copy()
    if "rsi" not in df.columns:
        df = rsi(df, rsi_period)

    rsi_val = df["rsi"]

    # Stochastic RSI = (RSI - RSI_min) / (RSI_max - RSI_min) * 100
    rsi_min = rsi_val.rolling(stoch_period).min()
    rsi_max = rsi_val.rolling(stoch_period).max()
    stoch_rsi_raw = (rsi_val - rsi_min) / (rsi_max - rsi_min) * 100
    stoch_rsi_raw = stoch_rsi_raw.fillna(50)  # 初始无数据时填50（中性）

    # %K = SMA of Stochastic RSI
    df["stoch_rsi_k"] = stoch_rsi_raw.rolling(k_period).mean()
    # %D = SMA of %K
    df["stoch_rsi_d"] = df["stoch_rsi_k"].rolling(d_period).mean()

    return df


def cci(df: pd.DataFrame, period: int = 20) -> pd.DataFrame:
    """CCI 顺势指标（Commodity Channel Index）。

    衡量价格偏离统计平均值的程度。

    Args:
        df: 含 'high', 'low', 'close' 列的 DataFrame
        period: CCI 周期

    Returns:
        DataFrame，新增列: cci
    """
    df = df.copy()
    # 典型价格
    tp = (df["high"] + df["low"] + df["close"]) / 3
    tp_sma = tp.rolling(period).mean()
    # Mean Deviation
    mad = tp.rolling(period).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    df["cci"] = (tp - tp_sma) / (0.015 * mad)
    return df
