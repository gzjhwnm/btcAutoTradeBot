"""
背离策略 (MACD + RSI 背离) - 参数化版本

入场:
  - 价格创新低但MACD柱未创新低 + RSI背离 → 做多
  - 价格创新高但MACD柱未创新高 + RSI背离 → 做空

出场:
  - MACD柱状图反向交叉
  - 止损: sl_atr_mult × ATR
  - 最大持仓: 48 bars
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Any


class DivergenceStrategy:
    name = "Divergence"

    def __init__(self, lookback: int = 50,
                 sl_atr_mult: float = 1.5, tp_atr_mult: float = 3.0,
                 atr_period: int = 14):
        self.lookback = lookback
        self.sl_atr_mult = sl_atr_mult
        self.tp_atr_mult = tp_atr_mult
        self.atr_period = atr_period

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df['close']

        # MACD
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        df['macd'] = ema12 - ema26
        df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
        df['macd_hist'] = df['macd'] - df['macd_signal']

        # RSI
        delta = close.diff()
        gain = delta.where(delta > 0, 0.0)
        loss = (-delta).where(delta < 0, 0.0)
        avg_gain = gain.rolling(14).mean()
        avg_loss = loss.rolling(14).mean()
        rs = avg_gain / avg_loss.replace(0, 1e-10)
        df['rsi14'] = 100 - (100 / (1 + rs))

        # ATR
        high, low = df['high'], df['low']
        tr = pd.concat([
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ], axis=1).max(axis=1)
        df['atr14'] = tr.rolling(self.atr_period).mean()

        return df

    def _detect_divergence(self, df: pd.DataFrame) -> Optional[str]:
        if len(df) < self.lookback:
            return None

        recent = df.iloc[-self.lookback:]
        prices = recent['close'].values
        macd_hist = recent['macd_hist'].values
        rsi = recent['rsi14'].values

        # 找价格局部低点
        price_lows_idx = []
        for i in range(2, len(prices) - 2):
            if prices[i] <= prices[i - 1] and prices[i] <= prices[i - 2] and \
               prices[i] <= prices[i + 1] and prices[i] <= prices[i + 2]:
                price_lows_idx.append(i)

        # 找价格局部高点
        price_highs_idx = []
        for i in range(2, len(prices) - 2):
            if prices[i] >= prices[i - 1] and prices[i] >= prices[i - 2] and \
               prices[i] >= prices[i + 1] and prices[i] >= prices[i + 2]:
                price_highs_idx.append(i)

        # 看涨背离
        if len(price_lows_idx) >= 2:
            i1, i2 = price_lows_idx[-2:]
            if prices[i2] < prices[i1] and macd_hist[i2] > macd_hist[i1] and rsi[i2] > rsi[i1]:
                return 'bullish'

        # 看跌背离
        if len(price_highs_idx) >= 2:
            i1, i2 = price_highs_idx[-2:]
            if prices[i2] > prices[i1] and macd_hist[i2] < macd_hist[i1] and rsi[i2] < rsi[i1]:
                return 'bearish'

        return None

    def generate_entry_signal(
        self, df: pd.DataFrame, multi_tf: Optional[Dict[str, pd.DataFrame]] = None
    ) -> Dict[str, Any]:
        curr = df.iloc[-1]

        atr = curr.get('atr14', 0)
        if atr <= 0:
            return {'signal': 'none'}

        divergence = self._detect_divergence(df)
        if divergence is None:
            return {'signal': 'none'}

        if divergence == 'bullish':
            return {
                'signal': 'long',
                'stoploss': round(curr['close'] - self.sl_atr_mult * atr, 2),
                'takeprofit': round(curr['close'] + self.tp_atr_mult * atr, 2),
                'reason': 'MACD+RSI看涨背离',
            }
        elif divergence == 'bearish':
            return {
                'signal': 'short',
                'stoploss': round(curr['close'] + self.sl_atr_mult * atr, 2),
                'takeprofit': round(curr['close'] - self.tp_atr_mult * atr, 2),
                'reason': 'MACD+RSI看跌背离',
            }

        return {'signal': 'none'}

    def generate_exit_signal(
        self, df: pd.DataFrame, position_info: Dict[str, Any]
    ) -> Dict[str, bool]:
        curr = df.iloc[-1]
        prev = df.iloc[-2]
        side = position_info['side']

        if side == 'long' and prev['macd_hist'] > 0 and curr['macd_hist'] <= 0:
            return {'should_exit': True, 'reason': 'MACD柱转负'}
        if side == 'short' and prev['macd_hist'] < 0 and curr['macd_hist'] >= 0:
            return {'should_exit': True, 'reason': 'MACD柱转正'}

        return {'should_exit': False}
