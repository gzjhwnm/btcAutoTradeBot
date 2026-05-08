"""
indicators - 技术指标模块

提供纯 pandas/numpy 实现的技术指标计算，不依赖 talib，保持独立性。
包含趋势、动量、波动率、量价四大类指标。

所有指标函数签名: def xxx(df: pd.DataFrame, **params) -> pd.DataFrame
输入包含 OHLCV 列的 DataFrame，返回原 DataFrame + 新增指标列。
"""

from indicators.trend import (
    ema,
    ema_cross,
    macd,
    adx,
    supertrend,
    ichimoku,
    ema_slope,
)
from indicators.momentum import (
    rsi,
    rsi_divergence,
    stochastic_rsi,
    cci,
)
from indicators.volatility import (
    atr,
    bollinger_bands,
    keltner_channel,
    squeeze,
    volatility_regime,
)
from indicators.volume import (
    volume_ema,
    obv,
    vwap,
    volume_profile_signal,
)

__all__ = [
    # Trend
    "ema", "ema_cross", "macd", "adx", "supertrend", "ichimoku", "ema_slope",
    # Momentum
    "rsi", "rsi_divergence", "stochastic_rsi", "cci",
    # Volatility
    "atr", "bollinger_bands", "keltner_channel", "squeeze", "volatility_regime",
    # Volume
    "volume_ema", "obv", "vwap", "volume_profile_signal",
]
