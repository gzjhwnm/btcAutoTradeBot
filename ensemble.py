"""
ensemble.py - 策略组合/投票系统

多个策略独立产生信号，通过投票机制决定最终交易方向。
支持多种组合方式:
  1. 多数投票 (majority): >= N/2 策略同方向才开仓
  2. 一致投票 (unanimous): 所有策略同方向才开仓
  3. 加权投票 (weighted): 按各策略历史表现加权
  4. 信号聚合 (aggregate): 统计多/空信号数，差值超过阈值才交易
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Tuple
from copy import deepcopy


class EnsembleStrategy:
    """策略组合投票系统。"""

    def __init__(self, strategies: list, mode: str = 'majority',
                 min_signals: int = 2, weights: Dict[str, float] = None,
                 name: str = 'Ensemble'):
        """
        Args:
            strategies: 策略实例列表
            mode: 投票模式 'majority' / 'unanimous' / 'weighted' / 'aggregate'
            min_signals: 最少需要几个策略产生信号
            weights: 加权模式下的权重 {策略名: 权重}
            name: 组合名称
        """
        self.sub_strategies = strategies
        self.mode = mode
        self.min_signals = min_signals
        self.weights = weights or {}
        self.name = name

        if not self.weights:
            # 默认等权
            self.weights = {s.name: 1.0 for s in strategies}

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """计算所有子策略的指标。"""
        for strat in self.sub_strategies:
            df = strat.calculate_indicators(df)
        return df

    def generate_entry_signal(
        self, df: pd.DataFrame, multi_tf: Optional[Dict[str, pd.DataFrame]] = None
    ) -> Dict[str, Any]:
        """收集所有子策略信号并投票。"""
        signals = []
        reasons = []

        for strat in self.sub_strategies:
            try:
                sig = strat.generate_entry_signal(df, multi_tf)
                if sig.get('signal') in ('long', 'short'):
                    signals.append(sig)
                    reasons.append(f"{strat.name}:{sig.get('reason', '')}")
            except Exception:
                continue

        # 信号不足
        if len(signals) < self.min_signals:
            return {'signal': 'none'}

        long_count = sum(1 for s in signals if s['signal'] == 'long')
        short_count = sum(1 for s in signals if s['signal'] == 'short')
        total = len(signals)

        if self.mode == 'majority':
            threshold = total / 2
            if long_count > threshold:
                return self._build_signal('long', signals, reasons)
            elif short_count > threshold:
                return self._build_signal('short', signals, reasons)

        elif self.mode == 'unanimous':
            if long_count == total:
                return self._build_signal('long', signals, reasons)
            elif short_count == total:
                return self._build_signal('short', signals, reasons)

        elif self.mode == 'weighted':
            long_weight = sum(self.weights.get(s['reason'].split(':')[0], 1.0)
                              for s in signals if s['signal'] == 'long')
            short_weight = sum(self.weights.get(s['reason'].split(':')[0], 1.0)
                               for s in signals if s['signal'] == 'short')
            total_weight = long_weight + short_weight

            if total_weight > 0:
                if long_weight / total_weight > 0.65:
                    return self._build_signal('long', signals, reasons)
                elif short_weight / total_weight > 0.65:
                    return self._build_signal('short', signals, reasons)

        elif self.mode == 'aggregate':
            diff = long_count - short_count
            if diff >= self.min_signals:
                return self._build_signal('long', signals, reasons)
            elif diff <= -self.min_signals:
                return self._build_signal('short', signals, reasons)

        return {'signal': 'none'}

    def _build_signal(self, side: str, signals: list, reasons: list) -> Dict[str, Any]:
        """根据多个信号的止损止盈取中位数/最保守值。"""
        curr = signals[0]  # 所有策略看到的是同一根K线

        # 从信号中提取止损止盈
        sl_values = [s.get('stoploss') for s in signals if s.get('stoploss') and s['signal'] == side]
        tp_values = [s.get('takeprofit') for s in signals if s.get('takeprofit') and s['signal'] == side]

        # 取最保守的止损 (做多取最高止损，做空取最低止损)
        if side == 'long':
            stoploss = max(sl_values) if sl_values else None
            takeprofit = min(tp_values) if tp_values else None
        else:
            stoploss = min(sl_values) if sl_values else None
            takeprofit = max(tp_values) if tp_values else None

        # 如果没有子策略给出同方向的SL/TP，从第一个信号取
        if stoploss is None:
            for s in signals:
                if s.get('stoploss'):
                    stoploss = s['stoploss']
                    break
        if takeprofit is None:
            for s in signals:
                if s.get('takeprofit'):
                    takeprofit = s['takeprofit']
                    break

        return {
            'signal': side,
            'stoploss': round(stoploss, 2) if stoploss else None,
            'takeprofit': round(takeprofit, 2) if takeprofit else None,
            'reason': f'投票{len(signals)}票|' + '|'.join(reasons),
        }

    def generate_exit_signal(
        self, df: pd.DataFrame, position_info: Dict[str, Any]
    ) -> Dict[str, bool]:
        """任一子策略发出出场信号则出场 (OR逻辑，保守)。"""
        exit_signals = []

        for strat in self.sub_strategies:
            try:
                sig = strat.generate_exit_signal(df, position_info)
                if sig.get('should_exit', False):
                    exit_signals.append(sig.get('reason', strat.name))
            except Exception:
                continue

        if exit_signals:
            return {'should_exit': True, 'reason': '|'.join(exit_signals[:2])}

        return {'should_exit': False}
