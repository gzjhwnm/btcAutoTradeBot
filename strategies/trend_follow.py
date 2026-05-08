"""
趋势跟踪策略 (EMA交叉 + ADX过滤) - 参数化版本

入场:
  - EMA_fast 上穿 EMA_slow (金叉) → 做多
  - EMA_fast 下穿 EMA_slow (死叉) → 做空
  - ADX > adx_threshold 确认趋势强度
  - 多时间框架: 4h EMA 方向一致

出场:
  - EMA_fast 回穿 EMA_slow (反向交叉)
  - 止损: sl_atr_mult × ATR(14)
  - 止盈: tp_atr_mult × ATR(14)
  - 最大持仓: 72 bars
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Any


class TrendFollowStrategy:
    name = "TrendFollow"

    def __init__(self, ema_fast: int = 12, ema_slow: int = 26,
                 adx_threshold: float = 25,
                 sl_atr_mult: float = 2.0, tp_atr_mult: float = 4.0,
                 atr_period: int = 14):
        self.ema_fast = ema_fast
        self.ema_slow = ema_slow
        self.adx_threshold = adx_threshold
        self.sl_atr_mult = sl_atr_mult
        self.tp_atr_mult = tp_atr_mult
        self.atr_period = atr_period

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df['close']
        df['ema_fast'] = close.ewm(span=self.ema_fast, adjust=False).mean()
        df['ema_slow'] = close.ewm(span=self.ema_slow, adjust=False).mean()
        df['ema50'] = close.ewm(span=50, adjust=False).mean()

        # ATR
        high, low = df['high'], df['low']
        tr = pd.concat([
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ], axis=1).max(axis=1)
        df['atr14'] = tr.rolling(self.atr_period).mean()

        # ADX
        plus_dm = high.diff()
        minus_dm = -low.diff()
        plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
        minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)

        atr_s = tr.rolling(self.atr_period).mean()
        plus_di = 100 * (plus_dm.rolling(self.atr_period).mean() / atr_s)
        minus_di = 100 * (minus_dm.rolling(self.atr_period).mean() / atr_s)

        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
        df['adx'] = dx.rolling(self.atr_period).mean()

        # 交叉信号
        df['ema_cross_up'] = (df['ema_fast'].shift(1) <= df['ema_slow'].shift(1)) & (df['ema_fast'] > df['ema_slow'])
        df['ema_cross_down'] = (df['ema_fast'].shift(1) >= df['ema_slow'].shift(1)) & (df['ema_fast'] < df['ema_slow'])

        return df

    def generate_entry_signal(
        self, df: pd.DataFrame, multi_tf: Optional[Dict[str, pd.DataFrame]] = None
    ) -> Dict[str, Any]:
        curr = df.iloc[-1]

        if curr.get('adx', 0) < self.adx_threshold:
            return {'signal': 'none'}

        # 多时间框架过滤
        if multi_tf and '4h' in multi_tf:
            tf4h = multi_tf['4h']
            if len(tf4h) >= 50:
                tf4h_ema50 = tf4h['close'].ewm(span=50, adjust=False).mean().iloc[-1]
                tf4h_prev = tf4h['close'].ewm(span=50, adjust=False).mean().iloc[-2] if len(tf4h) >= 51 else tf4h_ema50
                tf4h_trend_up = tf4h_ema50 > tf4h_prev
            else:
                tf4h_trend_up = True
        else:
            tf4h_trend_up = True

        atr = curr.get('atr14', 0)
        if atr <= 0:
            return {'signal': 'none'}

        if curr.get('ema_cross_up', False) and tf4h_trend_up:
            return {
                'signal': 'long',
                'stoploss': round(curr['close'] - self.sl_atr_mult * atr, 2),
                'takeprofit': round(curr['close'] + self.tp_atr_mult * atr, 2),
                'reason': f'EMA金叉 ADX:{curr.get("adx", 0):.0f}',
            }

        if curr.get('ema_cross_down', False) and not tf4h_trend_up:
            return {
                'signal': 'short',
                'stoploss': round(curr['close'] + self.sl_atr_mult * atr, 2),
                'takeprofit': round(curr['close'] - self.tp_atr_mult * atr, 2),
                'reason': f'EMA死叉 ADX:{curr.get("adx", 0):.0f}',
            }

        return {'signal': 'none'}

    def generate_exit_signal(
        self, df: pd.DataFrame, position_info: Dict[str, Any]
    ) -> Dict[str, bool]:
        curr = df.iloc[-1]
        side = position_info['side']

        if side == 'long' and curr.get('ema_cross_down', False):
            return {'should_exit': True, 'reason': 'EMA死叉出场'}
        if side == 'short' and curr.get('ema_cross_up', False):
            return {'should_exit': True, 'reason': 'EMA金叉出场'}

        return {'should_exit': False}
