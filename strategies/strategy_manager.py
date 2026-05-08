"""
strategies.strategy_manager - 策略管理器

根据市场状态自动选择最合适的策略，或手动指定策略。
提供策略注册、切换、全策略评估等功能。
"""

import logging
from typing import Any, Dict, Optional

import pandas as pd

from strategies.base_strategy import BaseStrategy
from strategies.trend_follow import TrendFollowStrategy
from strategies.mean_reversion import MeanReversionStrategy
from strategies.breakout import BreakoutStrategy
from strategies.divergence import DivergenceStrategy

log = logging.getLogger(__name__)


class StrategyManager:
    """策略管理器 - 根据市场状态切换策略。

    支持两种模式:
    - 手动模式: 使用配置中指定的策略
    - 自动模式: 根据多时间框架市场状态自动选择最优策略

    Attributes:
        strategies: 已注册的策略字典。
        active: 当前激活的策略名称。
    """

    def __init__(self, config) -> None:
        """初始化策略管理器。

        Args:
            config: AppConfig 实例。
        """
        self.strategies: Dict[str, BaseStrategy] = {
            'trend_follow': TrendFollowStrategy(),
            'mean_reversion': MeanReversionStrategy(),
            'breakout': BreakoutStrategy(),
            'divergence': DivergenceStrategy(),
        }
        self.active: str = config.strategy.active_strategy
        self._auto_mode: bool = False
        log.info(f"策略管理器初始化 | 激活策略: {self.active} | 可用策略: {list(self.strategies.keys())}")

    def get_strategy(self, name: Optional[str] = None) -> BaseStrategy:
        """获取指定策略实例。

        Args:
            name: 策略名称。为 None 时返回当前激活策略。

        Returns:
            BaseStrategy 实例。

        Raises:
            ValueError: 策略名称不存在。
        """
        key = name or self.active
        if key not in self.strategies:
            raise ValueError(f"未知策略: {key}，可用策略: {list(self.strategies.keys())}")
        return self.strategies[key]

    def set_strategy(self, name: str) -> None:
        """手动切换策略。

        Args:
            name: 策略名称。

        Raises:
            ValueError: 策略名称不存在。
        """
        if name not in self.strategies:
            raise ValueError(f"未知策略: {name}，可用策略: {list(self.strategies.keys())}")
        old = self.active
        self.active = name
        log.info(f"策略切换: {old} → {name}")

    def set_auto_mode(self, enabled: bool = True) -> None:
        """启用/禁用自动策略选择模式。

        Args:
            enabled: 是否启用自动模式。
        """
        self._auto_mode = enabled
        log.info(f"自动策略选择: {'开启' if enabled else '关闭'}")

    def auto_select(
        self,
        df_1h: pd.DataFrame,
        df_4h: Optional[pd.DataFrame] = None,
    ) -> str:
        """根据市场状态自动选择策略。

        选择逻辑:
        1. 4h ADX > 25 且方向明确 → trend_follow
        2. 4h ADX < 20 且 1h ADX < 20 → mean_reversion
        3. 1h squeeze = True → breakout
        4. 1h 有背离信号 → divergence
        5. 默认 → trend_follow

        Args:
            df_1h: 1 小时 K 线数据。
            df_4h: 4 小时 K 线数据（可选）。

        Returns:
            推荐的策略名称。
        """
        from indicators.trend import adx, ema
        from indicators.volatility import squeeze

        recommended = 'trend_follow'  # 默认
        reasons: list = []

        # ---- 准备 4h 数据 ----
        if df_4h is not None and len(df_4h) >= 30:
            df_4h_calc = adx(df_4h, period=14)
            adx_4h = df_4h_calc['adx'].iloc[-1]
            plus_di_4h = df_4h_calc['plus_di'].iloc[-1]
            minus_di_4h = df_4h_calc['minus_di'].iloc[-1]

            # 强趋势 → trend_follow
            if adx_4h > 25:
                direction = '上升' if plus_di_4h > minus_di_4h else '下降'
                recommended = 'trend_follow'
                reasons.append(f"4h ADX={adx_4h:.1f}>25 {direction}趋势")
            # 无趋势 → mean_reversion
            elif adx_4h < 20:
                reasons.append(f"4h ADX={adx_4h:.1f}<20 无趋势")

                # 再检查 1h ADX
                if len(df_1h) >= 30:
                    df_1h_calc = adx(df_1h, period=14)
                    adx_1h = df_1h_calc['adx'].iloc[-1]
                    if adx_1h < 20:
                        recommended = 'mean_reversion'
                        reasons.append(f"1h ADX={adx_1h:.1f}<20 震荡市")

        # ---- 准备 1h 数据 ----
        if len(df_1h) >= 30:
            from indicators.momentum import rsi, rsi_divergence

            # Squeeze 检测
            df_1h_sq = squeeze(df_1h)
            if df_1h_sq['squeeze'].iloc[-1]:
                recommended = 'breakout'
                reasons.append("1h Squeeze=True 波动率压缩")

            # 背离检测
            df_1h_div = rsi(df_1h)
            df_1h_div = rsi_divergence(df_1h_div, period=14, lookback=20)
            if df_1h_div['rsi_bullish_div'].iloc[-1] or df_1h_div['rsi_bearish_div'].iloc[-1]:
                recommended = 'divergence'
                div_type = '底背离' if df_1h_div['rsi_bullish_div'].iloc[-1] else '顶背离'
                reasons.append(f"1h RSI{div_type}")

        # 切换策略
        if recommended != self.active:
            old = self.active
            self.active = recommended
            log.info(f"自动策略切换: {old} → {recommended} | 原因: {'; '.join(reasons)}")
        else:
            log.debug(f"保持当前策略: {recommended} | 检查: {'; '.join(reasons) if reasons else '无明显信号'}")

        return recommended

    def evaluate_all(
        self,
        df: pd.DataFrame,
        multi_tf: Dict[str, pd.DataFrame],
    ) -> Dict[str, Dict[str, Any]]:
        """评估所有策略信号。

        对每个注册策略计算入场信号，返回汇总结果。

        Args:
            df: 主时间框架 K 线数据。
            multi_tf: 多时间框架数据字典。

        Returns:
            策略评估结果字典:
            {
                'strategy_name': {
                    'signal': 'long'|'short'|'none',
                    'strength': float,
                    'reason': str,
                    'stoploss': float|None,
                    'takeprofit': float|None,
                },
                ...
            }
        """
        results: Dict[str, Dict[str, Any]] = {}

        for name, strategy in self.strategies.items():
            try:
                # 计算指标
                df_calc = strategy.calculate_indicators(df)

                # 生成入场信号
                signal = strategy.generate_entry_signal(df_calc, multi_tf)
                results[name] = signal

                log.debug(
                    f"策略评估 {name}: signal={signal['signal']}, "
                    f"strength={signal['strength']}, reason={signal['reason']}"
                )
            except Exception as e:
                log.error(f"策略 {name} 评估失败: {e}")
                results[name] = {
                    'signal': 'none',
                    'strength': 0.0,
                    'reason': f'评估失败: {e}',
                    'stoploss': None,
                    'takeprofit': None,
                }

        return results

    def get_best_signal(
        self,
        df: pd.DataFrame,
        multi_tf: Dict[str, pd.DataFrame],
    ) -> Dict[str, Any]:
        """获取所有策略中强度最高的信号。

        Args:
            df: 主时间框架 K 线数据。
            multi_tf: 多时间框架数据。

        Returns:
            最强信号字典，包含额外的 'strategy' 字段标明来源策略。
        """
        all_signals = self.evaluate_all(df, multi_tf)

        best: Dict[str, Any] = {
            'signal': 'none',
            'strength': 0.0,
            'reason': '无有效信号',
            'strategy': None,
            'stoploss': None,
            'takeprofit': None,
        }

        for name, sig in all_signals.items():
            if sig['signal'] != 'none' and sig['strength'] > best['strength']:
                best = {
                    'signal': sig['signal'],
                    'strength': sig['strength'],
                    'reason': f"[{name}] {sig['reason']}",
                    'strategy': name,
                    'stoploss': sig.get('stoploss'),
                    'takeprofit': sig.get('takeprofit'),
                }

        return best

    def list_strategies(self) -> Dict[str, str]:
        """列出所有可用策略及其描述。

        Returns:
            {策略名: 描述} 字典。
        """
        return {name: s.description for name, s in self.strategies.items()}
