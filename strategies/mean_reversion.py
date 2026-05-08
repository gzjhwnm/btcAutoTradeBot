"""
均值回归策略 (RSI + 布林带) - 参数化版本

入场:
  - RSI < rsi_oversold 且 价格触及/跌破布林下轨 → 做多
  - RSI > rsi_overbought 且 价格触及/突破布林上轨 → 做空
  - 连续3根阴线 + RSI < 35 → 强做多信号

出场:
  - RSI 回到 50 中性区域
  - 止损: 布林带宽度的1.5倍
  - 最大持仓: 48 bars
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Any


class MeanReversionStrategy:
    name = "MeanRevert"

    def __init__(self, rsi_period: int = 14, bb_period: int = 20, bb_std: float = 2.0,
                 rsi_oversold: float = 30, rsi_overbought: float = 70,
                 sl_bb_mult: float = 1.5):
        self.rsi_period = rsi_period
        self.bb_period = bb_period
        self.bb_std = bb_std
        self.rsi_oversold = rsi_oversold
        self.rsi_overbought = rsi_overbought
        self.sl_bb_mult = sl_bb_mult

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df['close']

        # RSI
        delta = close.diff()
        gain = delta.where(delta > 0, 0.0)
        loss = (-delta).where(delta < 0, 0.0)
        avg_gain = gain.rolling(self.rsi_period).mean()
        avg_loss = loss.rolling(self.rsi_period).mean()
        rs = avg_gain / avg_loss.replace(0, 1e-10)
        df['rsi14'] = 100 - (100 / (1 + rs))

        # Bollinger Bands
        sma = close.rolling(self.bb_period).mean()
        std = close.rolling(self.bb_period).std()
        df['bb_upper'] = sma + self.bb_std * std
        df['bb_lower'] = sma - self.bb_std * std
        df['bb_mid'] = sma
        df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / sma

        # 连续K线
        direction = np.sign(close.diff())
        consecutive = direction.copy()
        for i in range(1, len(consecutive)):
            if direction.iloc[i] == direction.iloc[i - 1] and direction.iloc[i] != 0:
                consecutive.iloc[i] = consecutive.iloc[i - 1] + direction.iloc[i]
            else:
                consecutive.iloc[i] = direction.iloc[i]
        df['consecutive'] = consecutive

        return df

    def generate_entry_signal(
        self, df: pd.DataFrame, multi_tf: Optional[Dict[str, pd.DataFrame]] = None
    ) -> Dict[str, Any]:
        curr = df.iloc[-1]

        rsi = curr.get('rsi14', 50)
        price = curr['close']
        low = curr['low']
        high = curr['high']

        bb_width = curr.get('bb_width', 0)
        if bb_width <= 0:
            return {'signal': 'none'}

        sl_distance = curr['bb_upper'] - curr['bb_lower']

        # 做多
        if rsi < self.rsi_oversold and low <= curr['bb_lower']:
            return {
                'signal': 'long',
                'stoploss': round(price - sl_distance * self.sl_bb_mult, 2),
                'takeprofit': round(curr['bb_mid'], 2),
                'reason': f'RSI:{rsi:.0f} BB下轨',
            }

        # 强做多: 连续阴线
        cons = curr.get('consecutive', 0)
        if cons <= -3 and rsi < 35:
            return {
                'signal': 'long',
                'stoploss': round(price - sl_distance * self.sl_bb_mult, 2),
                'takeprofit': round(curr['bb_mid'], 2),
                'reason': f'连跌{int(abs(cons))}根 RSI:{rsi:.0f}',
            }

        # 做空
        if rsi > self.rsi_overbought and high >= curr['bb_upper']:
            return {
                'signal': 'short',
                'stoploss': round(price + sl_distance * self.sl_bb_mult, 2),
                'takeprofit': round(curr['bb_mid'], 2),
                'reason': f'RSI:{rsi:.0f} BB上轨',
            }

        return {'signal': 'none'}

    def generate_exit_signal(
        self, df: pd.DataFrame, position_info: Dict[str, Any]
    ) -> Dict[str, bool]:
        curr = df.iloc[-1]
        side = position_info['side']
        rsi = curr.get('rsi14', 50)

        if side == 'long' and rsi > 55:
            return {'should_exit': True, 'reason': f'RSI回到中性{rsi:.0f}'}
        if side == 'short' and rsi < 45:
            return {'should_exit': True, 'reason': f'RSI回到中性{rsi:.0f}'}

        return {'should_exit': False}
