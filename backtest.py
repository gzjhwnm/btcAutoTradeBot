"""
backtest.py - BTC/USDT 策略回测 (增强版)

支持:
- 参数优化后的策略
- 多维过滤器管道
- 策略组合投票
- Walk-forward 验证

初始资金: 100U
手续费: 0.1% (maker/taker)
"""

import os
import sys
import time
import logging
import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
OPT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'optimization_results')
os.makedirs(OPT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 数据加载
# ---------------------------------------------------------------------------

def load_data(days: int = 180) -> pd.DataFrame:
    from fetch_data import get_or_fetch
    return get_or_fetch(days=days)


def load_multi_tf_data(days: int = 190) -> Dict[str, pd.DataFrame]:
    df_1h = load_data(days=days)
    df_4h = df_1h.copy()
    df_4h['timestamp'] = pd.to_datetime(df_4h['timestamp'])
    df_4h = df_4h.set_index('timestamp').resample('4h').agg({
        'open': 'first', 'high': 'max', 'low': 'min',
        'close': 'last', 'volume': 'sum',
    }).dropna().reset_index()
    return {'4h': df_4h}


# ---------------------------------------------------------------------------
# 回测引擎 (带过滤器)
# ---------------------------------------------------------------------------

class BacktestResult:
    def __init__(self, strategy_name: str, initial_capital: float):
        self.strategy_name = strategy_name
        self.initial_capital = initial_capital
        self.trades: List[Dict[str, Any]] = []
        self.equity_curve: List[float] = [initial_capital]
        self._filters_blocked = 0

    @property
    def total_trades(self) -> int:
        return len(self.trades)

    @property
    def winning_trades(self) -> int:
        return sum(1 for t in self.trades if t['pnl_pct'] > 0)

    @property
    def losing_trades(self) -> int:
        return sum(1 for t in self.trades if t['pnl_pct'] <= 0)

    @property
    def win_rate(self) -> float:
        return (self.winning_trades / self.total_trades * 100) if self.trades else 0.0

    @property
    def total_pnl_pct(self) -> float:
        return sum(t['pnl_pct'] for t in self.trades) if self.trades else 0.0

    @property
    def total_pnl_usd(self) -> float:
        capital = self.initial_capital
        for t in self.trades:
            capital *= (1 + t['pnl_pct'] / 100)
        return capital - self.initial_capital

    @property
    def final_capital(self) -> float:
        return self.initial_capital + self.total_pnl_usd

    @property
    def avg_win_pct(self) -> float:
        wins = [t['pnl_pct'] for t in self.trades if t['pnl_pct'] > 0]
        return np.mean(wins) if wins else 0.0

    @property
    def avg_loss_pct(self) -> float:
        losses = [t['pnl_pct'] for t in self.trades if t['pnl_pct'] <= 0]
        return np.mean(losses) if losses else 0.0

    @property
    def profit_factor(self) -> float:
        tw = sum(t['pnl_pct'] for t in self.trades if t['pnl_pct'] > 0)
        tl = abs(sum(t['pnl_pct'] for t in self.trades if t['pnl_pct'] <= 0))
        if tl == 0:
            return float('inf') if tw > 0 else 0.0
        return tw / tl

    @property
    def max_drawdown_pct(self) -> float:
        peak = self.equity_curve[0]
        max_dd = 0.0
        for eq in self.equity_curve:
            if eq > peak:
                peak = eq
            dd = (peak - eq) / peak * 100
            max_dd = max(max_dd, dd)
        return max_dd

    @property
    def sharpe_ratio(self) -> float:
        if len(self.equity_curve) < 2:
            return 0.0
        returns = pd.Series(self.equity_curve).pct_change().dropna()
        if returns.std() == 0:
            return 0.0
        return (returns.mean() / returns.std()) * np.sqrt(8760)

    @property
    def long_trades(self) -> int:
        return sum(1 for t in self.trades if t['side'] == 'long')

    @property
    def short_trades(self) -> int:
        return sum(1 for t in self.trades if t['side'] == 'short')

    @property
    def avg_holding_bars(self) -> float:
        return np.mean([t['bars_held'] for t in self.trades]) if self.trades else 0.0


def run_backtest(
    strategy,
    df: pd.DataFrame,
    multi_tf_df: Optional[Dict[str, pd.DataFrame]] = None,
    initial_capital: float = 100.0,
    fee_pct: float = 0.001,
    filter_pipeline=None,
    max_bars_held: int = 72,
    start_skip: int = 80,
) -> BacktestResult:
    """带过滤器的回测引擎。"""
    result = BacktestResult(strategy.name, initial_capital)
    capital = initial_capital

    df = strategy.calculate_indicators(df.copy())

    if len(df) <= start_skip:
        return result

    # 预计算 multi_tf 的 timestamp 数组 + searchsorted 索引，避免每根 bar 布尔过滤
    _mtf_arrays = {}  # {tf_name: timestamps_np_array (int64 for searchsorted)}
    if multi_tf_df:
        for tf_name, tf_df_full in multi_tf_df.items():
            _mtf_arrays[tf_name] = pd.to_datetime(tf_df_full['timestamp']).astype('int64').values

    in_position = False
    position_side = None
    entry_price = 0.0
    entry_idx = 0
    stoploss = None
    takeprofit = None
    entry_reason = ''

    # 过滤器状态
    dd_filter = None
    if filter_pipeline:
        for f in filter_pipeline.filters:
            if f.__class__.__name__ == 'DrawdownFilter':
                dd_filter = f
                break

    for i in range(start_skip, len(df)):
        current_bar = df.iloc[i]
        price = current_bar['close']
        high = current_bar['high']
        low = current_bar['low']

        df_slice = df.iloc[:i + 1].copy()

        # 用 searchsorted 快速定位 multi_tf 截止位置
        multi_tf_slice = {}
        if multi_tf_df:
            current_ts = pd.to_datetime(df.iloc[i]['timestamp']).value
            for tf_name, tf_df_full in multi_tf_df.items():
                idx = np.searchsorted(_mtf_arrays[tf_name], current_ts, side='right')
                if idx > 0:
                    multi_tf_slice[tf_name] = tf_df_full.iloc[:idx]

        if not in_position:
            signal = strategy.generate_entry_signal(df_slice, multi_tf_slice)

            if signal.get('signal') in ('long', 'short'):
                signal_side = signal['signal']

                # 过滤器检查
                if filter_pipeline:
                    passed, reasons_ok, reasons_fail = filter_pipeline.check(
                        df_slice, signal_side=signal_side
                    )
                    if not passed:
                        result._filters_blocked += 1
                        continue

                in_position = True
                position_side = signal_side
                entry_price = price
                entry_idx = i
                stoploss = signal.get('stoploss')
                takeprofit = signal.get('takeprofit')
                entry_reason = signal.get('reason', '')

        else:
            closed = False
            close_reason = ''
            close_price = price

            # 止损止盈
            if position_side == 'long':
                if stoploss is not None and low <= stoploss:
                    close_price = stoploss
                    close_reason = '止损'
                    closed = True
                elif takeprofit is not None and high >= takeprofit:
                    close_price = takeprofit
                    close_reason = '止盈'
                    closed = True
            elif position_side == 'short':
                if stoploss is not None and high >= stoploss:
                    close_price = stoploss
                    close_reason = '止损'
                    closed = True
                elif takeprofit is not None and low <= takeprofit:
                    close_price = takeprofit
                    close_reason = '止盈'
                    closed = True

            # 策略出场
            if not closed:
                pos_info = {
                    'side': position_side,
                    'entry_price': entry_price,
                    'entry_time': str(df.iloc[entry_idx]['timestamp']),
                }
                exit_sig = strategy.generate_exit_signal(df_slice, pos_info)
                if exit_sig.get('should_exit', False):
                    close_price = price
                    close_reason = exit_sig.get('reason', '策略出场')
                    closed = True

            bars_held = i - entry_idx
            if not closed and bars_held >= max_bars_held:
                close_price = price
                close_reason = f'超时({max_bars_held}bars)'
                closed = True

            if closed:
                if position_side == 'long':
                    pnl_pct_raw = (close_price - entry_price) / entry_price * 100
                else:
                    pnl_pct_raw = (entry_price - close_price) / entry_price * 100

                pnl_pct = pnl_pct_raw - fee_pct * 200
                capital *= (1 + pnl_pct / 100)

                result.trades.append({
                    'side': position_side,
                    'entry_time': df.iloc[entry_idx]['timestamp'],
                    'exit_time': df.iloc[i]['timestamp'],
                    'entry_price': round(entry_price, 2),
                    'exit_price': round(close_price, 2),
                    'pnl_pct': round(pnl_pct, 4),
                    'reason': close_reason,
                    'entry_reason': entry_reason,
                    'bars_held': bars_held,
                })

                # 更新回撤过滤器
                if dd_filter:
                    dd_filter.update(capital, pnl_pct)

                in_position = False
                position_side = None
                stoploss = None
                takeprofit = None

        result.equity_curve.append(capital)

    return result


# ---------------------------------------------------------------------------
# 结果展示
# ---------------------------------------------------------------------------

def print_results(results: List[BacktestResult], title: str = ''):
    print("\n" + "=" * 100)
    if title:
        print(f"  {title}")
    print(f"  Capital: $100  |  Fee: 0.1%/side")
    print("=" * 100)

    sorted_r = sorted(results, key=lambda r: r.final_capital, reverse=True)

    header = (
        f"{'#':^4}| {'Strategy':^18} | {'Trades':^6} | {'Win%':^6} | "
        f"AvgW%  | AvgL%   | {'PF':^5} | "
        f"PnL%    | {'Final':^9} | {'DD':^6} | Sharpe | Blocked"
    )
    print(header)
    print("-" * 100)

    for rank, r in enumerate(sorted_r, 1):
        medal = {1: "[1st]", 2: "[2nd]", 3: "[3rd]"}.get(rank, f" [{rank}]")
        pf = f"{r.profit_factor:.2f}" if r.profit_factor != float('inf') else " INF"
        line = (
            f"{medal:^5}| {r.strategy_name:^18} | {r.total_trades:^6} | "
            f"{r.win_rate:^5.1f}% | {r.avg_win_pct:^5.2f}% | {r.avg_loss_pct:^6.2f}% | "
            f"{pf:^5} | {r.total_pnl_pct:^6.2f}% | ${r.final_capital:^8.2f} | "
            f"{r.max_drawdown_pct:^5.1f}% | {r.sharpe_ratio:^5.2f} | {r._filters_blocked}"
        )
        print(line)

    print("-" * 100)

    # 冠军详情
    if sorted_r:
        best = sorted_r[0]
        print(f"\n*** BEST: {best.strategy_name} ***")
        print(f"  Final: ${best.final_capital:.2f}  Return: {best.total_pnl_pct:.2f}%  "
              f"WR: {best.win_rate:.1f}%  PF: {best.profit_factor:.2f}")
        print(f"  AvgW: +{best.avg_win_pct:.2f}%  AvgL: {best.avg_loss_pct:.2f}%  "
              f"DD: {best.max_drawdown_pct:.2f}%  Sharpe: {best.sharpe_ratio:.2f}")
        print(f"  Long/Short: {best.long_trades}/{best.short_trades}  "
              f"AvgHold: {best.avg_holding_bars:.1f}bars  "
              f"Filters blocked: {best._filters_blocked}")

        exit_reasons = {}
        for t in best.trades:
            k = t['reason'].split('|')[0].strip()
            exit_reasons[k] = exit_reasons.get(k, 0) + 1
        print(f"  Exits: {exit_reasons}")

        if best.trades:
            print(f"\n  Trade Log (last 15):")
            print(f"  {'Side':^5}| {'Entry':^16}| {'Entry$':^9}| {'Exit$':^9}| {'PnL%':^7}| {'Bars':^4}| Exit Reason")
            print(f"  {'-'*80}")
            for t in best.trades[-15:]:
                side = "LONG" if t['side'] == 'long' else "SHORT"
                entry_ts = pd.to_datetime(t['entry_time']).strftime('%m-%d %H:%M')
                pnl_mark = "+" if t['pnl_pct'] > 0 else ""
                print(
                    f"  {side:^5}| {entry_ts:^16}| {t['entry_price']:^9.1f}| "
                    f"{t['exit_price']:^9.1f}| {pnl_mark}{t['pnl_pct']:^6.2f}%| "
                    f"{t['bars_held']:^4}| {t['reason'][:35]}"
                )

    print()
    return sorted_r


# ---------------------------------------------------------------------------
# 主函数
# ---------------------------------------------------------------------------

def main():
    logging.basicConfig(level=logging.WARNING)

    initial_capital = 100.0
    days = 180

    # 1. 加载数据
    print(f"Loading BTC/USDT 1h data ({days} days)...")
    df = load_data(days)
    print(f"  OK: {len(df)} bars  Range: {df['timestamp'].iloc[0]} ~ {df['timestamp'].iloc[-1]}")

    print(f"\nPreparing 4h timeframe...")
    multi_tf = load_multi_tf_data(days + 10)
    print(f"  OK: 4h = {len(multi_tf['4h'])} bars")

    # 2. 创建过滤器管道
    from filters import (
        VolatilityFilter, VolumeFilter, SessionFilter,
        TrendAlignmentFilter, DrawdownFilter, FilterPipeline,
    )

    # ========== 基准: 无过滤器、默认参数 ==========
    print(f"\n{'='*60}")
    print(f"PHASE 1: Baseline (default params, no filters)")
    print(f"{'='*60}")

    from strategies.trend_follow import TrendFollowStrategy
    from strategies.mean_reversion import MeanReversionStrategy
    from strategies.breakout import BreakoutStrategy
    from strategies.divergence import DivergenceStrategy

    baseline_strategies = [
        TrendFollowStrategy(),
        MeanReversionStrategy(),
        BreakoutStrategy(),
        DivergenceStrategy(),
    ]

    baseline_results = []
    for strat in baseline_strategies:
        print(f"  [{strat.name}]", end="", flush=True)
        t0 = time.time()
        try:
            r = run_backtest(strat, df.copy(), multi_tf_df=multi_tf,
                             initial_capital=initial_capital)
            baseline_results.append(r)
            print(f"  {r.total_trades} trades  WR:{r.win_rate:.0f}%  "
                  f"PnL:{r.total_pnl_pct:+.1f}%  Final:${r.final_capital:.2f}  ({time.time()-t0:.1f}s)")
        except Exception as e:
            print(f"  ERROR: {e}")

    print_results(baseline_results, "Phase 1: Baseline (Default Params, No Filters)")

    # ========== 参数优化 ==========
    print(f"\n{'='*60}")
    print(f"PHASE 2: Parameter Optimization (grid search)")
    print(f"{'='*60}")

    opt_cache = os.path.join(OPT_DIR, 'optimized_params.json')
    all_opt_results = {}

    if os.path.exists(opt_cache):
        print(f"  Loading cached optimization results...")
        with open(opt_cache, 'r') as f:
            all_opt_results = json.load(f)
    else:
        from optimizer import optimize_all_strategies
        all_opt_results = optimize_all_strategies(df, multi_tf, walk_forward_folds=2)

        # 保存
        save_results = {}
        for name, res_list in all_opt_results.items():
            save_results[name] = []
            for r in res_list:
                sr = dict(r)
                sr['params'] = {str(k): v for k, v in r['params'].items()}
                save_results[name].append(sr)

        with open(opt_cache, 'w') as f:
            json.dump(save_results, f, indent=2)
        print(f"  Saved to {opt_cache}")

    # 打印优化结果
    print(f"\n  Optimization Summary:")
    for name, results in all_opt_results.items():
        best = results[0]
        print(f"    {name:14s}: {best['params']}  "
              f"Score:{best['score']}  PF:{best['avg_pf']}  PnL:{best['avg_pnl']}%  "
              f"WR:{best['avg_wr']}%  DD:{best['avg_dd']}%")

    # 用最佳参数创建优化策略
    opt_strategies = []
    strategy_classes = {
        'TrendFollow': TrendFollowStrategy,
        'MeanRevert': MeanReversionStrategy,
        'Breakout': BreakoutStrategy,
        'Divergence': DivergenceStrategy,
    }
    name_map = {'TrendFollow': 'TrendFollow', 'MeanRevert': 'MeanRevert',
                'Breakout': 'Breakout', 'Divergence': 'Divergence'}

    for key in all_opt_results:
        best_params = all_opt_results[key][0]['params']
        cls = strategy_classes[name_map.get(key, key)]
        opt_strategies.append(cls(**{str(k): v for k, v in best_params.items()}))

    opt_results = []
    for strat in opt_strategies:
        print(f"  [{strat.name}]", end="", flush=True)
        t0 = time.time()
        try:
            r = run_backtest(strat, df.copy(), multi_tf_df=multi_tf,
                             initial_capital=initial_capital)
            opt_results.append(r)
            print(f"  {r.total_trades} trades  WR:{r.win_rate:.0f}%  "
                  f"PnL:{r.total_pnl_pct:+.1f}%  Final:${r.final_capital:.2f}  ({time.time()-t0:.1f}s)")
        except Exception as e:
            print(f"  ERROR: {e}")

    print_results(opt_results, "Phase 2: Optimized Params (No Filters)")

    # ========== 过滤器 ==========
    print(f"\n{'='*60}")
    print(f"PHASE 3: Optimized + Filters")
    print(f"{'='*60}")

    # 创建带过滤器的策略
    filter_strategies = []
    for key in all_opt_results:
        best_params = all_opt_results[key][0]['params']
        cls = strategy_classes[name_map.get(key, key)]
        filter_strategies.append(cls(**{str(k): v for k, v in best_params.items()}))

    # 过滤器管道
    pipeline = FilterPipeline([
        VolatilityFilter(atr_period=14, lookback=100, low_pct=15, high_pct=92),
        VolumeFilter(period=20, threshold=0.8),
        SessionFilter(sessions=['eu', 'us']),
        TrendAlignmentFilter(ma_period=50, allow_range=False, adx_threshold=18),
    ])

    print(f"  Filters: Volatility | Volume | Session(EU+US) | TrendAlign")

    filtered_results = []
    for strat in filter_strategies:
        print(f"  [{strat.name}]", end="", flush=True)
        t0 = time.time()
        try:
            r = run_backtest(strat, df.copy(), multi_tf_df=multi_tf,
                             initial_capital=initial_capital,
                             filter_pipeline=pipeline)
            filtered_results.append(r)
            print(f"  {r.total_trades} trades  WR:{r.win_rate:.0f}%  "
                  f"PnL:{r.total_pnl_pct:+.1f}%  Final:${r.final_capital:.2f}  "
                  f"Blocked:{r._filters_blocked}  ({time.time()-t0:.1f}s)")
        except Exception as e:
            print(f"  ERROR: {e}")

    print_results(filtered_results, "Phase 3: Optimized + Filters")

    # ========== 策略组合 ==========
    print(f"\n{'='*60}")
    print(f"PHASE 4: Ensemble (Optimized + Filters + Voting)")
    print(f"{'='*60}")

    from ensemble import EnsembleStrategy

    # 重新创建策略实例（组合需要新实例，因为指标计算会修改df）
    ensemble_strats = []
    for key in all_opt_results:
        best_params = all_opt_results[key][0]['params']
        cls = strategy_classes[name_map.get(key, key)]
        ensemble_strats.append(cls(**{str(k): v for k, v in best_params.items()}))

    # 多种组合模式
    ensembles = [
        EnsembleStrategy(
            deepcopy(ensemble_strats),
            mode='majority', min_signals=2,
            name='Ens-Majority'
        ),
        EnsembleStrategy(
            [ensemble_strats[0], ensemble_strats[2]],  # TrendFollow + Breakout
            mode='unanimous', min_signals=2,
            name='Ens-Trend+Break'
        ),
        EnsembleStrategy(
            [ensemble_strats[1], ensemble_strats[3]],  # MeanRevert + Divergence
            mode='majority', min_signals=2,
            name='Ens-Mean+Div'
        ),
    ]

    ensemble_results = []
    for ens in ensembles:
        print(f"  [{ens.name}]", end="", flush=True)
        t0 = time.time()
        try:
            r = run_backtest(ens, df.copy(), multi_tf_df=multi_tf,
                             initial_capital=initial_capital,
                             filter_pipeline=pipeline)
            ensemble_results.append(r)
            print(f"  {r.total_trades} trades  WR:{r.win_rate:.0f}%  "
                  f"PnL:{r.total_pnl_pct:+.1f}%  Final:${r.final_capital:.2f}  "
                  f"Blocked:{r._filters_blocked}  ({time.time()-t0:.1f}s)")
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()

    print_results(ensemble_results, "Phase 4: Ensemble (Optimized + Filters + Voting)")

    # ========== 总冠军 ==========
    print(f"\n{'='*60}")
    print(f"FINAL CHAMPIONSHIP")
    print(f"{'='*60}")

    all_results = baseline_results + opt_results + filtered_results + ensemble_results
    print_results(all_results, "All Strategies Combined Ranking")

    # 保存最终结果
    final = sorted(all_results, key=lambda r: r.final_capital, reverse=True)[0]
    print(f"\n  *** CHAMPION: {final.strategy_name} ***")
    print(f"  *** Final Capital: ${final.final_capital:.2f} ***")
    print(f"  *** Total Return: {final.total_pnl_pct:.2f}% ***")


if __name__ == '__main__':
    main()
