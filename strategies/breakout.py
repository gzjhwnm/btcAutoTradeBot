"""
突破策略 (唐奇安通道 + 成交量确认) - 参数化版本

入场:
  - 价格突破 dc_period 周期最高价 + 成交量 > vol_threshold × 均量 → 做多
  - 价格跌破 dc_period 周期最低价 + 成交量 > vol_threshold × 均量 → 做空

出场:
  - 止损: sl_atr_mult × ATR(14)
  - 止盈: tp_atr_mult × ATR(14)
  - 回到通道内 + 连续2根反向K线
  - 最大持仓: 48 bars
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Any


class BreakoutStrategy:
    name = "Breakout"

    def __init__(self, dc_period: int = 20, vol_threshold: float = 1.2,
                 sl_atr_mult: float = 1.5, tp_atr_mult: float = 3.0,
                 atr_period: int = 14):
        self.dc_period = dc_period
        self.vol_threshold = vol_threshold
        self.sl_atr_mult = sl_atr_mult
        self.tp_atr_mult = tp_atr_mult
        self.atr_period = atr_period

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        high, low, close, volume = df['high'], df['low'], df['close'], df['volume']

        # Donchian Channel
        df['dc_upper'] = high.rolling(self.dc_period).max().shift(1)
        df['dc_lower'] = low.rolling(self.dc_period).min().shift(1)
        df['dc_mid'] = (df['dc_upper'] + df['dc_lower']) / 2

        # 成交量均线
        df['vol_ma20'] = volume.rolling(self.dc_period).mean()

        # ATR
        tr = pd.concat([
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ], axis=1).max(axis=1)
        df['atr14'] = tr.rolling(self.atr_period).mean()

        # 突破信号
        df['breakout_up'] = (df['close'] > df['dc_upper']) & (df['close'].shift(1) <= df['dc_upper'].shift(1))
        df['breakout_down'] = (df['close'] < df['dc_lower']) & (df['close'].shift(1) >= df['dc_lower'].shift(1))

        return df

    def generate_entry_signal(
        self, df: pd.DataFrame, multi_tf: Optional[Dict[str, pd.DataFrame]] = None
    ) -> Dict[str, Any]:
        curr = df.iloc[-1]

        atr = curr.get('atr14', 0)
        if atr <= 0:
            return {'signal': 'none'}

        vol_ma = curr.get('vol_ma20', 0)
        if vol_ma <= 0:
            return {'signal': 'none'}

        vol_ratio = curr['volume'] / vol_ma

        # 多时间框架波动过滤
        if multi_tf and '4h' in multi_tf:
            tf4h = multi_tf['4h']
            if len(tf4h) >= 14:
                tf4h_tr = pd.concat([
                    tf4h['high'] - tf4h['low'],
                    (tf4h['high'] - tf4h['close'].shift(1)).abs(),
                    (tf4h['low'] - tf4h['close'].shift(1)).abs(),
                ], axis=1).max(axis=1)
                tf4h_atr = tf4h_tr.rolling(14).mean()
                tf4h_atr_avg = tf4h_atr.mean()
                trending = tf4h_atr.iloc[-1] > tf4h_atr_avg * 0.8
            else:
                trending = True
        else:
            trending = True

        if not trending:
            return {'signal': 'none'}

        if curr.get('breakout_up', False) and vol_ratio > self.vol_threshold:
            return {
                'signal': 'long',
                'stoploss': round(curr['close'] - self.sl_atr_mult * atr, 2),
                'takeprofit': round(curr['close'] + self.tp_atr_mult * atr, 2),
                'reason': f'突破上轨 Vol×{vol_ratio:.1f}',
            }

        if curr.get('breakout_down', False) and vol_ratio > self.vol_threshold:
            return {
                'signal': 'short',
                'stoploss': round(curr['close'] + self.sl_atr_mult * atr, 2),
                'takeprofit': round(curr['close'] - self.tp_atr_mult * atr, 2),
                'reason': f'突破下轨 Vol×{vol_ratio:.1f}',
            }

        return {'signal': 'none'}

    def generate_exit_signal(
        self, df: pd.DataFrame, position_info: Dict[str, Any]
    ) -> Dict[str, bool]:
        curr = df.iloc[-1]
        prev = df.iloc[-2]
        side = position_info['side']

        if side == 'long':
            if (curr['close'] < curr['dc_upper'] and
                    curr['close'] < curr['open'] and
                    prev['close'] < prev['open']):
                return {'should_exit': True, 'reason': '回到通道+连阴'}
        elif side == 'short':
            if (curr['close'] > curr['dc_lower'] and
                    curr['close'] > curr['open'] and
                    prev['close'] > prev['open']):
                return {'should_exit': True, 'reason': '回到通道+连阳'}

        return {'should_exit': False}
