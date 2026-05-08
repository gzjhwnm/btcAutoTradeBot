"""
500U 完整回测: 快速参数优化 + 过滤器 + 组合
极简网格: 每策略8-16组合, 总共约50组合
不复制df, 直接传原始df给run_backtest (策略内部不修改df)
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import time
import logging
import json
import numpy as np

OUT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'backtest_500u_result.txt')
log_file = open(OUT_FILE, 'w', encoding='utf-8')

def p(msg=''):
    print(msg)
    log_file.write(msg + '\n')
    log_file.flush()

logging.basicConfig(level=logging.WARNING)

INITIAL_CAPITAL = 500.0
DAYS = 180

# 1. 加载数据
p(f"Loading BTC/USDT 1h data ({DAYS} days)...")
from backtest import load_data, load_multi_tf_data, run_backtest
df = load_data(days=DAYS)
p(f"  {len(df)} bars  {df['timestamp'].iloc[0]} ~ {df['timestamp'].iloc[-1]}")

multi_tf = load_multi_tf_data(DAYS + 10)
p(f"  4h: {len(multi_tf['4h'])} bars")

# 2. 极简参数优化 (每参数2值)
from strategies.trend_follow import TrendFollowStrategy
from strategies.mean_reversion import MeanReversionStrategy
from strategies.breakout import BreakoutStrategy
from strategies.divergence import DivergenceStrategy
from optimizer import ParameterGrid, optimize_strategy

opt_cache = os.path.join('optimization_results', 'optimized_params.json')
os.makedirs('optimization_results', exist_ok=True)

# 手动定义极简网格并直接跑, 避免df.copy()
param_grids = {
    'TrendFollow': {
        'grid': ParameterGrid(ema_fast=[12, 15], ema_slow=[21, 26], adx_threshold=[20], sl_atr_mult=[2.0], tp_atr_mult=[4.0]),
        'cls': TrendFollowStrategy,
    },  # 4 combos
    'MeanRevert': {
        'grid': ParameterGrid(rsi_period=[14, 21], bb_period=[20], rsi_oversold=[25, 30], rsi_overbought=[70, 75]),
        'cls': MeanReversionStrategy,
    },  # 8 combos
    'Breakout': {
        'grid': ParameterGrid(dc_period=[20, 30], vol_threshold=[0.8], sl_atr_mult=[1.5], tp_atr_mult=[3.0, 4.0]),
        'cls': BreakoutStrategy,
    },  # 4 combos
    'Divergence': {
        'grid': ParameterGrid(lookback=[40, 60], sl_atr_mult=[1.5, 2.0], tp_atr_mult=[3.0]),
        'cls': DivergenceStrategy,
    },  # 4 combos
}  # Total: 20 combos

if os.path.exists(opt_cache):
    p("Loading cached optimization results...")
    with open(opt_cache, 'r') as f:
        all_opt_results = json.load(f)
else:
    p("Running parameter optimization (20 combos total)...")
    all_opt_results = {}
    t_total = time.time()

    for name, info in param_grids.items():
        t0 = time.time()
        grid = info['grid']
        cls = info['cls']
        combos = grid.generate()
        p(f"  {name} ({len(combos)} combos)...")

        strat_results = []
        for params in combos:
            strat = cls(**params)
            try:
                r = run_backtest(strat, df, multi_tf_df=multi_tf, initial_capital=100.0, start_skip=80)
            except:
                continue

            pf = r.profit_factor if r.profit_factor != float('inf') else 0
            score = (min(pf, 3.0) * 40 + max(r.sharpe_ratio, -3) * 15
                     - r.max_drawdown_pct * 2 + min(r.win_rate, 60) * 0.15
                     + min(r.total_trades, 30) * 0.1)
            strat_results.append({
                'params': params, 'score': round(score, 2),
                'avg_pf': round(pf, 3), 'avg_sharpe': round(r.sharpe_ratio, 2),
                'avg_wr': round(r.win_rate, 1), 'avg_dd': round(r.max_drawdown_pct, 1),
                'avg_pnl': round(r.total_pnl_pct, 2), 'avg_trades': r.total_trades,
            })

        strat_results.sort(key=lambda x: x['score'], reverse=True)
        all_opt_results[name] = strat_results[:3]
        elapsed = time.time() - t0
        best = strat_results[0] if strat_results else None
        if best:
            p(f"    Done {elapsed:.1f}s - Best: {best['params']} Score:{best['score']}")
        else:
            p(f"    Done {elapsed:.1f}s - No valid results!")

    p(f"  Total: {time.time()-t_total:.1f}s")

    # Save
    save = {}
    for k, v in all_opt_results.items():
        save[k] = [{**r, 'params': {str(pk): pv for pk, pv in r['params'].items()}} for r in v]
    with open(opt_cache, 'w') as f:
        json.dump(save, f, indent=2)

p("\nOptimized Parameters:")
for name, results in all_opt_results.items():
    if results:
        best = results[0]
        p(f"  {name:14s}: {best['params']}  Score:{best['score']}  PF:{best['avg_pf']}  PnL:{best['avg_pnl']}%")

# 3. 创建策略 + 过滤器
from ensemble import EnsembleStrategy
from filters import VolatilityFilter, VolumeFilter, SessionFilter, TrendAlignmentFilter, FilterPipeline
from copy import deepcopy

strategy_classes = {
    'TrendFollow': TrendFollowStrategy,
    'MeanRevert': MeanReversionStrategy,
    'Breakout': BreakoutStrategy,
    'Divergence': DivergenceStrategy,
}

pipeline = FilterPipeline([
    VolatilityFilter(atr_period=14, lookback=100, low_pct=15, high_pct=92),
    VolumeFilter(period=20, threshold=0.8),
    SessionFilter(sessions=['eu', 'us']),
    TrendAlignmentFilter(ma_period=50, allow_range=False, adx_threshold=18),
])

# ===== Phase 2: 优化参数 (无过滤器) =====
p(f"\n{'='*70}")
p(f"  PHASE 2: Optimized Params (No Filters) - Initial: ${INITIAL_CAPITAL}")
p(f"{'='*70}")

opt_results = []
for key in all_opt_results:
    if not all_opt_results[key]:
        continue
    best_params = all_opt_results[key][0]['params']
    cls = strategy_classes[key]
    strat = cls(**best_params)
    t0 = time.time()
    r = run_backtest(strat, df, multi_tf_df=multi_tf, initial_capital=INITIAL_CAPITAL)
    opt_results.append(r)
    p(f"  {strat.name:20s} {r.total_trades:3d} trades WR:{r.win_rate:4.0f}% "
      f"PnL:{r.total_pnl_pct:+6.1f}% Final:${r.final_capital:8.2f} "
      f"DD:{r.max_drawdown_pct:5.1f}% PF:{r.profit_factor:5.2f} "
      f"Sharpe:{r.sharpe_ratio:5.2f} ({time.time()-t0:.0f}s)")

# ===== Phase 3: 优化参数 + 过滤器 =====
p(f"\n{'='*70}")
p(f"  PHASE 3: Optimized + Filters - Initial: ${INITIAL_CAPITAL}")
p(f"{'='*70}")

filter_results = []
for key in all_opt_results:
    if not all_opt_results[key]:
        continue
    best_params = all_opt_results[key][0]['params']
    cls = strategy_classes[key]
    strat = cls(**best_params)
    t0 = time.time()
    r = run_backtest(strat, df, multi_tf_df=multi_tf,
                     initial_capital=INITIAL_CAPITAL, filter_pipeline=pipeline)
    filter_results.append(r)
    blk = getattr(r, '_filters_blocked', 0)
    p(f"  {strat.name:20s} {r.total_trades:3d} trades WR:{r.win_rate:4.0f}% "
      f"PnL:{r.total_pnl_pct:+6.1f}% Final:${r.final_capital:8.2f} "
      f"DD:{r.max_drawdown_pct:5.1f}% PF:{r.profit_factor:5.2f} "
      f"Sharpe:{r.sharpe_ratio:5.2f} Blk:{blk} ({time.time()-t0:.0f}s)")

# ===== Phase 4: Ensemble组合 =====
p(f"\n{'='*70}")
p(f"  PHASE 4: Ensemble (Optimized + Filters + Voting) - Initial: ${INITIAL_CAPITAL}")
p(f"{'='*70}")

ensemble_strats = []
for key in all_opt_results:
    if not all_opt_results[key]:
        continue
    best_params = all_opt_results[key][0]['params']
    cls = strategy_classes[key]
    ensemble_strats.append(cls(**best_params))

ensembles = [
    EnsembleStrategy(deepcopy(ensemble_strats), mode='majority', min_signals=2, name='Ens-Majority'),
    EnsembleStrategy([ensemble_strats[0], ensemble_strats[2]], mode='unanimous', min_signals=2, name='Ens-Trend+Break'),
    EnsembleStrategy([ensemble_strats[1], ensemble_strats[3]], mode='majority', min_signals=2, name='Ens-Mean+Div'),
    EnsembleStrategy([ensemble_strats[0], ensemble_strats[1]], mode='majority', min_signals=2, name='Ens-Trend+Mean'),
    EnsembleStrategy([ensemble_strats[0], ensemble_strats[3]], mode='majority', min_signals=2, name='Ens-Trend+Div'),
    EnsembleStrategy([ensemble_strats[2], ensemble_strats[3]], mode='majority', min_signals=2, name='Ens-Break+Div'),
]

ensemble_results = []
for ens in ensembles:
    t0 = time.time()
    try:
        r = run_backtest(ens, df, multi_tf_df=multi_tf,
                         initial_capital=INITIAL_CAPITAL, filter_pipeline=pipeline)
        ensemble_results.append(r)
        blk = getattr(r, '_filters_blocked', 0)
        p(f"  {ens.name:20s} {r.total_trades:3d} trades WR:{r.win_rate:4.0f}% "
          f"PnL:{r.total_pnl_pct:+6.1f}% Final:${r.final_capital:8.2f} "
          f"DD:{r.max_drawdown_pct:5.1f}% PF:{r.profit_factor:5.2f} "
          f"Sharpe:{r.sharpe_ratio:5.2f} Blk:{blk} ({time.time()-t0:.0f}s)")
    except Exception as e:
        p(f"  ERROR: {e}")
        import traceback; traceback.print_exc()

# ===== 总冠军排名 =====
p(f"\n{'='*70}")
p(f"  FINAL CHAMPIONSHIP (Initial: ${INITIAL_CAPITAL})")
p(f"{'='*70}")

all_results = opt_results + filter_results + ensemble_results
sorted_r = sorted(all_results, key=lambda r: r.final_capital, reverse=True)

p(f"\n{'#':^4}| {'Strategy':^20} | {'Trades':^6} | {'Win%':^6} | "
  f"{'AvgW%':^6} | {'AvgL%':^6} | {'PF':^5} | "
  f"{'PnL%':^7} | {'Final':^10} | {'DD':^6} | {'Sharpe':^6}")
p("-" * 105)

for rank, r in enumerate(sorted_r, 1):
    medal = {1: "[1st]", 2: "[2nd]", 3: "[3rd]"}.get(rank, f" [{rank}]")
    pf = f"{r.profit_factor:.2f}" if r.profit_factor != float('inf') else " INF"
    p(f"{medal:^5}| {r.strategy_name:^20} | {r.total_trades:^6} | "
      f"{r.win_rate:^5.1f}% | {r.avg_win_pct:^+5.2f}% | {r.avg_loss_pct:^+5.2f}% | "
      f"{pf:^5} | {r.total_pnl_pct:^+6.2f}% | ${r.final_capital:^9.2f} | "
      f"{r.max_drawdown_pct:^5.1f}% | {r.sharpe_ratio:^5.2f}")

p("-" * 105)

# Top 3 详情
for rank in range(min(3, len(sorted_r))):
    r = sorted_r[rank]
    medal = {1: "🥇", 2: "🥈", 3: "🥉"}.get(rank + 1, f"#{rank+1}")
    p(f"\n{medal} {r.strategy_name}")
    p(f"   ${INITIAL_CAPITAL:.2f} -> ${r.final_capital:.2f} (PnL: ${r.total_pnl_usd:+.2f}, {r.total_pnl_pct:+.2f}%)")
    p(f"   WR:{r.win_rate:.1f}%  PF:{r.profit_factor:.2f}  Sharpe:{r.sharpe_ratio:.2f}  DD:{r.max_drawdown_pct:.2f}%")
    p(f"   Long:{r.long_trades}  Short:{r.short_trades}  AvgHold:{r.avg_holding_bars:.1f}h  Trades:{r.total_trades}")

# 盈亏统计
profitable = sum(1 for r in all_results if r.total_pnl_usd > 0)
total = len(all_results)
p(f"\n{'='*70}")
p(f"  SUMMARY: {profitable}/{total} strategies profitable")
p(f"  Best: ${sorted_r[0].final_capital:.2f} (+{sorted_r[0].total_pnl_pct:.2f}%)")
p(f"  Worst: ${sorted_r[-1].final_capital:.2f} ({sorted_r[-1].total_pnl_pct:.2f}%)")
p(f"  Average Final: ${np.mean([r.final_capital for r in all_results]):.2f}")
p(f"{'='*70}")

log_file.close()
p(f"\nResult saved to {OUT_FILE}")
