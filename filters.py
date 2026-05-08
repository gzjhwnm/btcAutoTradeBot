"""
filters.py - 交易过滤器

在策略入场信号产生后、实际下单前进行二次过滤。
只有通过所有过滤器的信号才会执行交易。
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional


class FilterResult:
    """过滤器结果。"""

    def __init__(self, passed: bool, reason: str = ''):
        self.passed = passed
        self.reason = reason

    def __bool__(self):
        return self.passed


# ---------------------------------------------------------------------------
# 波动率过滤器
# ---------------------------------------------------------------------------

class VolatilityFilter:
    """波动率过滤器: 只在波动率处于合理区间时交易。

    过低 = 市场死寂，信号无意义
    过高 = 闪崩/插针，容易被止损

    Parameters:
        atr_period: ATR 计算周期
        lookback: 百分位回溯窗口
        low_pct: ATR百分位低于此值时禁止交易 (默认20%)
        high_pct: ATR百分位高于此值时禁止交易 (默认90%)
    """

    name = "Volatility"

    def __init__(self, atr_period: int = 14, lookback: int = 100,
                 low_pct: float = 20, high_pct: float = 90):
        self.atr_period = atr_period
        self.lookback = lookback
        self.low_pct = low_pct
        self.high_pct = high_pct

    def check(self, df: pd.DataFrame) -> FilterResult:
        curr = df.iloc[-1]

        atr_col = f'atr_{self.atr_period}'
        if atr_col not in df.columns:
            tr = pd.concat([
                df['high'] - df['low'],
                (df['high'] - df['close'].shift(1)).abs(),
                (df['low'] - df['close'].shift(1)).abs(),
            ], axis=1).max(axis=1)
            df[atr_col] = tr.rolling(self.atr_period).mean()

        atr_series = df[atr_col].dropna()
        if len(atr_series) < self.lookback:
            return FilterResult(True, '数据不足,放行')

        current_atr = atr_series.iloc[-1]
        atr_percentile = (atr_series.iloc[-self.lookback:] < current_atr).mean() * 100

        if atr_percentile < self.low_pct:
            return FilterResult(False, f'波动率过低 {atr_percentile:.0f}%<{self.low_pct}%')

        if atr_percentile > self.high_pct:
            return FilterResult(False, f'波动率过高 {atr_percentile:.0f}%>{self.high_pct}%')

        return FilterResult(True, f'波动率OK {atr_percentile:.0f}%')


# ---------------------------------------------------------------------------
# 成交量过滤器
# ---------------------------------------------------------------------------

class VolumeFilter:
    """成交量过滤器: 只在成交量放大时交易。

    Parameters:
        period: 成交量均线周期
        threshold: 成交量必须大于均值的倍数
    """

    name = "Volume"

    def __init__(self, period: int = 20, threshold: float = 1.0):
        self.period = period
        self.threshold = threshold

    def check(self, df: pd.DataFrame) -> FilterResult:
        curr = df.iloc[-1]

        vol_col = f'vol_ma_{self.period}'
        if vol_col not in df.columns:
            df[vol_col] = df['volume'].rolling(self.period).mean()

        vol_ma = curr.get(vol_col, 0)
        if vol_ma <= 0:
            return FilterResult(True, '无成交量数据,放行')

        ratio = curr['volume'] / vol_ma
        if ratio < self.threshold:
            return FilterResult(False, f'成交量不足 {ratio:.2f}x<{self.threshold}x')

        return FilterResult(True, f'成交量OK {ratio:.2f}x')


# ---------------------------------------------------------------------------
# 时段过滤器
# ---------------------------------------------------------------------------

class SessionFilter:
    """交易时段过滤器: 只在高流动性时段交易。

    BTC 24/7 但不同时段流动性差异大:
    - 欧洲时段: 14:00-20:00 UTC (北京时间 22:00-04:00)
    - 美洲时段: 19:00-03:00 UTC (北京时间 03:00-11:00)
    - 亚太时段: 其余时间 (流动性较低)

    Parameters:
        sessions: 允许交易的时段列表
            'eu' = 欧洲时段
            'us' = 美洲时段
            'asia' = 亚太时段
            'all' = 不限制
    """

    name = "Session"

    def __init__(self, sessions=None):
        if sessions is None:
            sessions = ['eu', 'us']  # 默认只交易欧美时段
        self.sessions = sessions

    def check(self, df: pd.DataFrame) -> FilterResult:
        if 'all' in self.sessions:
            return FilterResult(True)

        curr = df.iloc[-1]
        ts = pd.to_datetime(curr['timestamp'])

        hour_utc = ts.hour

        if 'eu' in self.sessions and 14 <= hour_utc < 20:
            return FilterResult(True, f'欧洲时段 {hour_utc}:00')
        if 'us' in self.sessions and (19 <= hour_utc or hour_utc < 3):
            return FilterResult(True, f'美洲时段 {hour_utc}:00')
        if 'asia' in self.sessions and 3 <= hour_utc < 14:
            return FilterResult(True, f'亚太时段 {hour_utc}:00')

        return FilterResult(False, f'低流动性时段 {hour_utc}:00 UTC')


# ---------------------------------------------------------------------------
# 趋势一致性过滤器
# ---------------------------------------------------------------------------

class TrendAlignmentFilter:
    """趋势一致性过滤器: 确保入场方向与大级别趋势一致。

    Parameters:
        ma_period: 大级别均线周期
        allow_range: 是否允许震荡市交易
        adx_threshold: ADX低于此值视为震荡市
    """

    name = "TrendAlign"

    def __init__(self, ma_period: int = 50, allow_range: bool = True,
                 adx_threshold: float = 20):
        self.ma_period = ma_period
        self.allow_range = allow_range
        self.adx_threshold = adx_threshold

    def check(self, df: pd.DataFrame, signal_side: str) -> FilterResult:
        curr = df.iloc[-1]

        ma_col = f'ma_{self.ma_period}'
        if ma_col not in df.columns:
            df[ma_col] = df['close'].rolling(self.ma_period).mean()

        ma_val = curr.get(ma_col, 0)
        price = curr['close']

        if ma_val <= 0:
            return FilterResult(True, '均线数据不足,放行')

        above_ma = price > ma_val

        # 检查 ADX 判断趋势/震荡
        adx = curr.get('adx', 25)
        is_trending = adx > self.adx_threshold

        if is_trending:
            # 趋势市: 方向必须一致
            if signal_side == 'long' and not above_ma:
                return FilterResult(False, f'做空趋势中做多 P<{ma_val:.0f}')
            if signal_side == 'short' and above_ma:
                return FilterResult(False, f'做多趋势中做空 P>{ma_val:.0f}')
            return FilterResult(True, f'趋势一致 {"多" if above_ma else "空"}')
        else:
            # 震荡市
            if self.allow_range:
                return FilterResult(True, '震荡市,允许交易')
            else:
                return FilterResult(False, '震荡市,禁止交易')


# ---------------------------------------------------------------------------
# 连续亏损过滤器
# ---------------------------------------------------------------------------

class DrawdownFilter:
    """回撤/连续亏损过滤器: 连续亏损后减少交易频率。

    Parameters:
        max_consecutive_loss: 最大连续亏损次数
        max_drawdown_pct: 最大允许回撤百分比
    """

    name = "Drawdown"

    def __init__(self, max_consecutive_loss: int = 3, max_drawdown_pct: float = 10):
        self.max_consecutive_loss = max_consecutive_loss
        self.max_drawdown_pct = max_drawdown_pct
        self._consecutive_losses = 0
        self._peak_capital = 100.0

    def reset(self):
        self._consecutive_losses = 0
        self._peak_capital = 100.0

    def update(self, capital: float, pnl_pct: float):
        """每笔交易后更新状态。"""
        if capital > self._peak_capital:
            self._peak_capital = capital

        if pnl_pct > 0:
            self._consecutive_losses = 0
        else:
            self._consecutive_losses += 1

    def check(self) -> FilterResult:
        if self._consecutive_losses >= self.max_consecutive_loss:
            return FilterResult(False, f'连亏{self._consecutive_losses}次,暂停')

        dd = (self._peak_capital - self._peak_capital) / self._peak_capital * 100
        if dd > self.max_drawdown_pct:
            return FilterResult(False, f'回撤{dd:.1f}%,暂停')

        return FilterResult(True)


# ---------------------------------------------------------------------------
# 过滤器管道
# ---------------------------------------------------------------------------

class FilterPipeline:
    """组合多个过滤器的管道。"""

    def __init__(self, filters: list = None):
        self.filters = filters or []

    def check(self, df: pd.DataFrame, signal_side: str = '',
              check_stateful: bool = True) -> tuple:
        """检查所有过滤器。

        Returns:
            (passed: bool, reasons: list)
        """
        reasons_passed = []
        reasons_failed = []

        for f in self.filters:
            if isinstance(f, DrawdownFilter):
                if not check_stateful:
                    continue
                result = f.check()
            elif isinstance(f, TrendAlignmentFilter):
                if not signal_side:
                    continue
                result = f.check(df, signal_side)
            else:
                result = f.check(df)

            if result.passed:
                reasons_passed.append(f"{f.name}: {result.reason}")
            else:
                reasons_failed.append(f"{f.name}: {result.reason}")

        return (len(reasons_failed) == 0, reasons_passed, reasons_failed)
