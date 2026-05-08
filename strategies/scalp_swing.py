"""
ScalpSwing策略 - 高频多空摆动策略

核心理念: 在震荡/趋势切换中快速多空切换，吃小波段
- 短周期EMA交叉做方向
- RSI摆动做确认 + 过滤假信号  
- ATR自适应止盈止损（窄止盈+合理止损）
- 不限制多空方向（不需要4h趋势一致）
- 快进快出，平均持仓10-20根bar

适合BTC 1h级别的高频摆动行情
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Any


class ScalpSwingStrategy:
    name = "ScalpSwing"

    def __init__(
        self,
        ema_fast: int = 8,
        ema_slow: int = 21,
        rsi_period: int = 10,
        rsi_pullback: float = 45,    # RSI回拉阈值，做多时RSI>此值才入场
        rsi_overbought: float = 75,
        rsi_oversold: float = 25,
        atr_period: int = 14,
        sl_atr_mult: float = 1.5,    # 窄止损
        tp_atr_mult: float = 2.5,    # 合理止盈
        min_atr_pct: float = 0.3,    # ATR/Price最小波动率，过滤死水行情
        adx_filter: bool = False,    # 是否启用ADX趋势过滤
    ):
        self.ema_fast = ema_fast
        self.ema_slow = ema_slow
        self.rsi_period = rsi_period
        self.rsi_pullback = rsi_pullback
        self.rsi_overbought = rsi_overbought
        self.rsi_oversold = rsi_oversold
        self.atr_period = atr_period
        self.sl_atr_mult = sl_atr_mult
        self.tp_atr_mult = tp_atr_mult
        self.min_atr_pct = min_atr_pct
        self.adx_filter = adx_filter

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df['close']
        high, low = df['high'], df['low']

        # EMA
        df['ema_fast'] = close.ewm(span=self.ema_fast, adjust=False).mean()
        df['ema_slow'] = close.ewm(span=self.ema_slow, adjust=False).mean()

        # ATR
        tr = pd.concat([
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ], axis=1).max(axis=1)
        df['atr14'] = tr.rolling(self.atr_period).mean()

        # RSI (用短周期，更灵敏)
        delta = close.diff()
        gain = delta.where(delta > 0, 0.0)
        loss = (-delta).where(delta < 0, 0.0)
        avg_gain = gain.rolling(self.rsi_period).mean()
        avg_loss = loss.rolling(self.rsi_period).mean()
        rs = avg_gain / avg_loss.replace(0, 1e-10)
        df['rsi'] = 100 - (100 / (1 + rs))

        # ADX (可选)
        if self.adx_filter:
            plus_dm = high.diff()
            minus_dm = -low.diff()
            plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
            minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)
            atr_s = tr.rolling(self.atr_period).mean()
            plus_di = 100 * (plus_dm.rolling(self.atr_period).mean() / atr_s)
            minus_di = 100 * (minus_dm.rolling(self.atr_period).mean() / atr_s)
            dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
            df['adx'] = dx.rolling(self.atr_period).mean()

        # EMA交叉信号
        df['cross_up'] = (df['ema_fast'].shift(1) <= df['ema_slow'].shift(1)) & (df['ema_fast'] > df['ema_slow'])
        df['cross_down'] = (df['ema_fast'].shift(1) >= df['ema_slow'].shift(1)) & (df['ema_fast'] < df['ema_slow'])

        # EMA排列状态 (用于跟踪趋势延续)
        df['trend_up'] = df['ema_fast'] > df['ema_slow']
        df['trend_down'] = df['ema_fast'] < df['ema_slow']

        return df

    def generate_entry_signal(
        self, df: pd.DataFrame, multi_tf: Optional[Dict[str, pd.DataFrame]] = None
    ) -> Dict[str, Any]:
        curr = df.iloc[-1]
        atr = curr.get('atr14', 0)

        # ATR太小 = 死水行情，跳过
        if atr <= 0:
            return {'signal': 'none'}
        atr_pct = atr / curr['close'] * 100
        if atr_pct < self.min_atr_pct:
            return {'signal': 'none'}

        rsi = curr.get('rsi', 50)

        # ====== 做多信号 ======
        # 条件1: 金叉（趋势反转） 或 趋势延续中的回拉
        is_long_cross = curr.get('cross_up', False)
        is_long_pullback = (
            curr.get('trend_up', False)          # EMA多头排列
            and df.iloc[-2].get('trend_up', False)  # 前一根也是多头
            and rsi < self.rsi_pullback           # RSI回拉到低位
            and rsi > self.rsi_oversold           # 但还没到超卖
            and curr['close'] > curr['ema_fast']  # 价格还在快EMA上方
        )

        if is_long_cross or is_long_pullback:
            # RSI不能太高（追高风险）
            if rsi < self.rsi_overbought:
                return {
                    'signal': 'long',
                    'stoploss': round(curr['close'] - self.sl_atr_mult * atr, 2),
                    'takeprofit': round(curr['close'] + self.tp_atr_mult * atr, 2),
                    'reason': f'{"金叉" if is_long_cross else "多头回拉"} RSI:{rsi:.0f}',
                }

        # ====== 做空信号 ======
        is_short_cross = curr.get('cross_down', False)
        is_short_pullback = (
            curr.get('trend_down', False)
            and df.iloc[-2].get('trend_down', False)
            and rsi > (100 - self.rsi_pullback)  # RSI回拉到高位
            and rsi < self.rsi_overbought
            and curr['close'] < curr['ema_fast']
        )

        if is_short_cross or is_short_pullback:
            if rsi > self.rsi_oversold:
                return {
                    'signal': 'short',
                    'stoploss': round(curr['close'] + self.sl_atr_mult * atr, 2),
                    'takeprofit': round(curr['close'] - self.tp_atr_mult * atr, 2),
                    'reason': f'{"死叉" if is_short_cross else "空头回拉"} RSI:{rsi:.0f}',
                }

        return {'signal': 'none'}

    def generate_exit_signal(
        self, df: pd.DataFrame, position_info: Dict[str, Any]
    ) -> Dict[str, bool]:
        curr = df.iloc[-1]
        side = position_info['side']

        # EMA反向交叉 → 强制出场
        if side == 'long' and curr.get('cross_down', False):
            return {'should_exit': True, 'reason': 'EMA死叉出场'}
        if side == 'short' and curr.get('cross_up', False):
            return {'should_exit': True, 'reason': 'EMA金叉出场'}

        # RSI极端值 → 保护性出场
        rsi = curr.get('rsi', 50)
        if side == 'long' and rsi > self.rsi_overbought:
            return {'should_exit': True, 'reason': f'RSI超买{rsi:.0f}出场'}
        if side == 'short' and rsi < self.rsi_oversold:
            return {'should_exit': True, 'reason': f'RSI超卖{rsi:.0f}出场'}

        return {'should_exit': False}
