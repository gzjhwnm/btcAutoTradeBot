"""
indicators.trend - 趋势类技术指标

包含 EMA、MACD、ADX、SuperTrend、Ichimoku、EMA斜率等趋势判断指标。
所有函数输入 pd.DataFrame（含 OHLCV 列），返回原 df + 新增指标列。
"""

import numpy as np
import pandas as pd


def ema(series: pd.Series, period: int) -> pd.Series:
    """计算指数移动平均线（EMA）。

    Args:
        series: 输入价格序列
        period: EMA 周期

    Returns:
        EMA 值序列
    """
    return series.ewm(span=period, adjust=False).mean()


def ema_cross(
    df: pd.DataFrame,
    fast: int = 8,
    medium: int = 21,
    slow: int = 50,
) -> pd.DataFrame:
    """EMA 交叉信号。

    计算快/中/慢三条 EMA，并检测金叉和死叉信号。

    Args:
        df: 含 'close' 列的 DataFrame
        fast: 快线周期
        medium: 中线周期
        slow: 慢线周期

    Returns:
        DataFrame，新增列: ema_f, ema_m, ema_s, ema_cross_signal
            ema_cross_signal: 1=金叉(快线从下穿上慢线), -1=死叉, 0=无
    """
    df = df.copy()
    df["ema_f"] = ema(df["close"], fast)
    df["ema_m"] = ema(df["close"], medium)
    df["ema_s"] = ema(df["close"], slow)

    # 金叉: 快线从下方穿越慢线；死叉: 快线从上方穿越慢线
    cross = pd.Series(0, index=df.index, dtype=float)
    golden = (df["ema_f"] > df["ema_s"]) & (df["ema_f"].shift(1) <= df["ema_s"].shift(1))
    death = (df["ema_f"] < df["ema_s"]) & (df["ema_f"].shift(1) >= df["ema_s"].shift(1))
    cross[golden] = 1.0
    cross[death] = -1.0
    df["ema_cross_signal"] = cross
    return df


def macd(
    df: pd.DataFrame,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> pd.DataFrame:
    """MACD 指标。

    Args:
        df: 含 'close' 列的 DataFrame
        fast: 快线 EMA 周期
        slow: 慢线 EMA 周期
        signal: 信号线 EMA 周期

    Returns:
        DataFrame，新增列: macd, macd_signal, macd_hist, macd_cross
            macd_cross: 1=金叉, -1=死叉, 0=无
    """
    df = df.copy()
    ema_fast = ema(df["close"], fast)
    ema_slow = ema(df["close"], slow)
    df["macd"] = ema_fast - ema_slow
    df["macd_signal"] = df["macd"].ewm(span=signal, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    # 交叉检测
    cross = pd.Series(0, index=df.index, dtype=float)
    golden = (df["macd"] > df["macd_signal"]) & (df["macd"].shift(1) <= df["macd_signal"].shift(1))
    death = (df["macd"] < df["macd_signal"]) & (df["macd"].shift(1) >= df["macd_signal"].shift(1))
    cross[golden] = 1.0
    cross[death] = -1.0
    df["macd_cross"] = cross
    return df


def adx(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """ADX 趋势强度指标。

    Args:
        df: 含 'high', 'low', 'close' 列的 DataFrame
        period: 计算周期

    Returns:
        DataFrame，新增列: adx, plus_di, minus_di
    """
    df = df.copy()
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # True Range
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    # +DM / -DM
    plus_dm = high.diff()
    minus_dm = -low.diff()
    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)

    # Wilder's smoothing
    atr_val = tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    plus_di_val = 100 * (
        plus_dm.ewm(alpha=1 / period, min_periods=period, adjust=False).mean() / atr_val
    )
    minus_di_val = 100 * (
        minus_dm.ewm(alpha=1 / period, min_periods=period, adjust=False).mean() / atr_val
    )
    dx = 100 * abs(plus_di_val - minus_di_val) / (plus_di_val + minus_di_val)
    adx_val = dx.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    df["atr"] = atr_val  # 也计算 ATR，方便后续使用
    df["plus_di"] = plus_di_val
    df["minus_di"] = minus_di_val
    df["adx"] = adx_val
    return df


def supertrend(
    df: pd.DataFrame,
    period: int = 10,
    multiplier: float = 3.0,
) -> pd.DataFrame:
    """SuperTrend 指标。

    基于 ATR 的趋势跟踪指标。

    Args:
        df: 含 'high', 'low', 'close' 列的 DataFrame
        period: ATR 周期
        multiplier: ATR 乘数

    Returns:
        DataFrame，新增列: st_upper, st_lower, st_direction
            st_direction: 1=多头趋势, -1=空头趋势
    """
    df = df.copy()
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # ATR
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr_val = tr.rolling(period).mean()

    # 基础上下轨
    hl2 = (high + low) / 2
    upper_band = hl2 + multiplier * atr_val
    lower_band = hl2 - multiplier * atr_val

    # SuperTrend 逻辑（向量化迭代）
    n = len(df)
    st_upper = np.full(n, np.nan)
    st_lower = np.full(n, np.nan)
    direction = np.zeros(n)

    st_upper[0] = upper_band.iloc[0]
    st_lower[0] = lower_band.iloc[0]

    for i in range(1, n):
        # 上轨: 取 min(当前upper_band, 前一上轨)，但不能高于前一上轨（如果仍在上方）
        if pd.isna(st_upper[i - 1]):
            st_upper[i] = upper_band.iloc[i]
        else:
            st_upper[i] = min(upper_band.iloc[i], st_upper[i - 1])
            if close.iloc[i - 1] > st_upper[i - 1]:
                st_upper[i] = upper_band.iloc[i]

        # 下轨: 取 max(当前lower_band, 前一下轨)，但不能低于前一下轨（如果仍在下方）
        if pd.isna(st_lower[i - 1]):
            st_lower[i] = lower_band.iloc[i]
        else:
            st_lower[i] = max(lower_band.iloc[i], st_lower[i - 1])
            if close.iloc[i - 1] < st_lower[i - 1]:
                st_lower[i] = lower_band.iloc[i]

        # 方向判断
        if direction[i - 1] == 1:
            if close.iloc[i] < st_lower[i - 1]:
                direction[i] = -1
            else:
                direction[i] = 1
        else:
            if close.iloc[i] > st_upper[i - 1]:
                direction[i] = 1
            else:
                direction[i] = -1

    df["st_upper"] = st_upper
    df["st_lower"] = st_lower
    df["st_direction"] = direction
    return df


def ichimoku(df: pd.DataFrame) -> pd.DataFrame:
    """一目均衡表（Ichimoku Cloud）。

    Args:
        df: 含 'high', 'low', 'close' 列的 DataFrame

    Returns:
        DataFrame，新增列:
            tenkan_sen (转换线, 9期),
            kijun_sen (基准线, 26期),
            senkou_span_a (先行带A),
            senkou_span_b (先行带B, 52期),
            chikou_span (迟行线)
    """
    df = df.copy()
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # 转换线 (9期)
    nine_period_high = high.rolling(9).max()
    nine_period_low = low.rolling(9).min()
    df["tenkan_sen"] = (nine_period_high + nine_period_low) / 2

    # 基准线 (26期)
    period26_high = high.rolling(26).max()
    period26_low = low.rolling(26).min()
    df["kijun_sen"] = (period26_high + period26_low) / 2

    # 先行带 A (转换线+基准线)/2，向前移26期
    df["senkou_span_a"] = ((df["tenkan_sen"] + df["kijun_sen"]) / 2).shift(26)

    # 先行带 B (52期最高+最低)/2，向前移26期
    period52_high = high.rolling(52).max()
    period52_low = low.rolling(52).min()
    df["senkou_span_b"] = ((period52_high + period52_low) / 2).shift(26)

    # 迟行线 (收盘价向后移26期)
    df["chikou_span"] = close.shift(-26)

    return df


def ema_slope(
    df: pd.DataFrame,
    period: int = 21,
    lookback: int = 3,
) -> pd.DataFrame:
    """EMA 斜率指标。

    计算 EMA 在过去 lookback 根K线的斜率（百分比变化率）。

    Args:
        df: 含 'close' 列的 DataFrame
        period: EMA 周期
        lookback: 回看期数

    Returns:
        DataFrame，新增列: ema_slope
    """
    df = df.copy()
    ema_val = ema(df["close"], period)
    df["ema_slope"] = (ema_val - ema_val.shift(lookback)) / ema_val.shift(lookback) * 100
    return df
