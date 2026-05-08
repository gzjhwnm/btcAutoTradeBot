"""
optimizer.py - 参数网格搜索优化器 (精简高效版)

全量数据评估 + Top-N 输出
"""

import numpy as np
import pandas as pd
import time
import logging
import json
import os
from typing import Dict, List, Any
from itertools import product

log = logging.getLogger(__name__)


class ParameterGrid:
    def __init__(self, **params):
        self.params = params

    def generate(self) -> List[Dict[str, Any]]:
        if not self.params:
            return [{}]
        keys = list(self.params.keys())
        values = list(self.params.values())
        combos = list(product(*values))
        return [dict(zip(keys, combo)) for combo in combos]

    @property
    def size(self) -> int:
        result = 1
        for v in self.params.values():
            result *= len(v)
        return result


def optimize_strategy(
    strategy_class,
    param_grid: ParameterGrid,
    df: pd.DataFrame,
    multi_tf_df: Dict[str, pd.DataFrame],
    initial_capital: float = 100.0,
    fee_pct: float = 0.001,
    top_n: int = 5,
) -> List[Dict[str, Any]]:
    """单策略参数优化 (全量评估, 不做 walk-forward 以加速)。"""
    from backtest import run_backtest

    combos = param_grid.generate()
    total = len(combos)
    log.info(f"  {total} 组合")

    # 预构建 multi_tf 最后时间戳
    results = []

    for idx, params in enumerate(combos):
        if (idx + 1) % max(1, total // 10) == 0 or idx == 0:
            log.info(f"  [{idx + 1}/{total}] {params}")

        strat = strategy_class(**params)

        try:
            result = run_backtest(
                strat, df.copy(), multi_tf_df=multi_tf_df,
                initial_capital=initial_capital, fee_pct=fee_pct,
                start_skip=80
            )
        except Exception as e:
            continue

        pf = result.profit_factor if result.profit_factor != float('inf') else 0

        # 评分: PF为主 + Sharpe - 回撤惩罚 + 交易次数适度
        score = (
            min(pf, 3.0) * 40
            + max(result.sharpe_ratio, -3) * 15
            - result.max_drawdown_pct * 2
            + min(result.win_rate, 60) * 0.15
            + min(result.total_trades, 30) * 0.1  # 鼓励适度交易
        )

        results.append({
            'params': params,
            'score': round(score, 2),
            'avg_pf': round(pf, 3),
            'avg_sharpe': round(result.sharpe_ratio, 2),
            'avg_wr': round(result.win_rate, 1),
            'avg_dd': round(result.max_drawdown_pct, 1),
            'avg_pnl': round(result.total_pnl_pct, 2),
            'avg_trades': result.total_trades,
            'last_final': result.final_capital,
        })

    results.sort(key=lambda x: x['score'], reverse=True)
    return results[:top_n]


def optimize_all_strategies(
    df: pd.DataFrame,
    multi_tf_df: Dict[str, pd.DataFrame],
    walk_forward_folds: int = 2,
) -> Dict[str, List[Dict[str, Any]]]:
    """优化所有策略。"""
    param_grids = {
        'TrendFollow': ParameterGrid(
            ema_fast=[8, 12, 15],
            ema_slow=[21, 26, 34],
            adx_threshold=[20, 25, 30],
            sl_atr_mult=[1.5, 2.0, 3.0],
            tp_atr_mult=[3.0, 4.0, 5.0],
        ),
        'MeanRevert': ParameterGrid(
            rsi_period=[10, 14, 21],
            bb_period=[15, 20, 25],
            rsi_oversold=[25, 30],
            rsi_overbought=[70, 75],
        ),
        'Breakout': ParameterGrid(
            dc_period=[15, 20, 30],
            vol_threshold=[0.8, 1.2],
            sl_atr_mult=[1.0, 1.5, 2.0],
            tp_atr_mult=[2.0, 3.0, 4.0],
        ),
        'Divergence': ParameterGrid(
            lookback=[40, 50, 60],
            sl_atr_mult=[1.0, 1.5, 2.0],
            tp_atr_mult=[2.0, 3.0, 4.0],
        ),
    }

    from strategies.trend_follow import TrendFollowStrategy
    from strategies.mean_reversion import MeanReversionStrategy
    from strategies.breakout import BreakoutStrategy
    from strategies.divergence import DivergenceStrategy

    strategy_map = {
        'TrendFollow': TrendFollowStrategy,
        'MeanRevert': MeanReversionStrategy,
        'Breakout': BreakoutStrategy,
        'Divergence': DivergenceStrategy,
    }

    all_results = {}

    for name, grid in param_grids.items():
        log.info(f"\n{'='*50}")
        log.info(f"优化: {name} ({grid.size} 组合)")
        log.info(f"{'='*50}")

        t0 = time.time()
        results = optimize_strategy(
            strategy_map[name], grid, df, multi_tf_df,
            initial_capital=100.0, top_n=3
        )
        elapsed = time.time() - t0

        all_results[name] = results
        log.info(f"\n  完成 ({elapsed:.1f}s)")
        log.info(f"  最佳: {results[0]['params']}")
        log.info(f"  Score:{results[0]['score']}  PF:{results[0]['avg_pf']}  "
                 f"PnL:{results[0]['avg_pnl']}%  WR:{results[0]['avg_wr']}%  "
                 f"DD:{results[0]['avg_dd']}%")

    return all_results
