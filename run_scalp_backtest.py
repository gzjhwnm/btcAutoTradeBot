# -*- coding: utf-8 -*-
"""
ScalpSwing 高频多空策略 500U 回测
对比: 固定仓位 vs 动态仓位(ATR自适应) vs 凯利仓位
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import time, logging, json, numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'backtest_scalp_result.txt')
F = open(OUT, 'w', encoding='utf-8')
def p(msg=''):
    print(msg); F.write(msg + '\n'); F.flush()

logging.basicConfig(level=logging.WARNING)

INITIAL = 500.0
DAYS = 180

p("=== ScalpSwing 500U Backtest ===")
p(f"Loading data ({DAYS}d)...")
from backtest import load_data, load_multi_tf_data
df = load_data(DAYS)
p(f"  {len(df)} bars  {df['timestamp'].iloc[0]} ~ {df['timestamp'].iloc[-1]}")
multi = load_multi_tf_data(DAYS + 10)
p(f"  4h: {len(multi['4h'])} bars")

from strategies.scalp_swing import ScalpSwingStrategy
from strategies.trend_follow import TrendFollowStrategy
from strategies.breakout import BreakoutStrategy
from filters import VolatilityFilter, VolumeFilter, FilterPipeline

# =============================================
# 1. ScalpSwing 参数扫描 (快速版)
# =============================================
p(f"\n{'='*70}")
p("  PHASE 1: ScalpSwing Parameter Scan")
p(f"{'='*70}")

from backtest import run_backtest

param_sets = [
    {'ema_fast': 5,  'ema_slow': 13, 'rsi_period': 7,  'sl_atr_mult': 1.0, 'tp_atr_mult': 2.0, 'rsi_pullback': 40, 'name': 'v1-Aggressive'},
    {'ema_fast': 8,  'ema_slow': 21, 'rsi_period': 10, 'sl_atr_mult': 1.5, 'tp_atr_mult': 2.5, 'rsi_pullback': 45, 'name': 'v2-Balanced'},
    {'ema_fast': 8,  'ema_slow': 21, 'rsi_period': 10, 'sl_atr_mult': 1.2, 'tp_atr_mult': 3.0, 'rsi_pullback': 45, 'name': 'v3-WideTP'},
    {'ema_fast': 5,  'ema_slow': 13, 'rsi_period': 7,  'sl_atr_mult': 1.0, 'tp_atr_mult': 1.5, 'rsi_pullback': 35, 'name': 'v4-Scalp'},
    {'ema_fast': 12, 'ema_slow': 26, 'rsi_period': 14, 'sl_atr_mult': 2.0, 'tp_atr_mult': 3.0, 'rsi_pullback': 50, 'name': 'v5-Conservative'},
    {'ema_fast': 6,  'ema_slow': 18, 'rsi_period': 8,  'sl_atr_mult': 1.0, 'tp_atr_mult': 2.0, 'rsi_pullback': 40, 'min_atr_pct': 0.2, 'name': 'v6-LowVol'},
    {'ema_fast': 8,  'ema_slow': 21, 'rsi_period': 10, 'sl_atr_mult': 1.5, 'tp_atr_mult': 2.5, 'rsi_pullback': 45, 'adx_filter': True, 'name': 'v7-WithADX'},
]

scan_results = []
for params in param_sets:
    name = params.pop('name')
    t0 = time.time()
    strat = ScalpSwingStrategy(**params)
    try:
        r = run_backtest(strat, df.copy(), multi_tf_df=multi, initial_capital=INITIAL, max_bars_held=48)
        scan_results.append((name, r, params))
        pf = f"{r.profit_factor:.2f}" if r.profit_factor != float('inf') else "INF"
        p(f"  {name:20s} {r.total_trades:3d}T WR:{r.win_rate:4.0f}% "
          f"PnL:{r.total_pnl_pct:+6.1f}% ${r.final_capital:7.2f} "
          f"DD:{r.max_drawdown_pct:5.1f}% PF:{pf} "
          f"AvgW:{r.avg_win_pct:+.2f}% AvgL:{r.avg_loss_pct:+.2f}% "
          f"L/S:{r.long_trades}/{r.short_trades} ({time.time()-t0:.0f}s)")
    except Exception as e:
        p(f"  {name:20s} ERROR: {e}")

# 选最佳参数
scan_results.sort(key=lambda x: x[1].final_capital, reverse=True)
best_name, best_r, best_params = scan_results[0]
p(f"\n  Best: {best_name} -> ${best_r.final_capital:.2f} ({best_r.total_pnl_pct:+.2f}%)")

# =============================================
# 2. 动态仓位回测 (ATR自适应)
# =============================================
p(f"\n{'='*70}")
p("  PHASE 2: Dynamic Position Sizing (ATR-based)")
p(f"{'='*70}")

def run_backtest_dynamic_size(strategy, df, multi_tf_df, initial_capital=500.0,
                                fee_pct=0.001, size_mode='fixed', start_skip=80, max_bars_held=48):
    """支持动态仓位的回测引擎"""
    from backtest import BacktestResult
    result = BacktestResult(strategy.name, initial_capital)
    capital = initial_capital

    df = strategy.calculate_indicators(df.copy())
    if len(df) <= start_skip:
        return result

    _mtf_arrays = {}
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
    position_size = 1.0  # 仓位倍数

    for i in range(start_skip, len(df)):
        current_bar = df.iloc[i]
        price = current_bar['close']
        high = current_bar['high']
        low = current_bar['low']

        df_slice = df.iloc[:i + 1].copy()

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

                # 动态仓位计算
                atr = current_bar.get('atr14', 0)
                if size_mode == 'atr_risk' and atr > 0:
                    # 风险1%的资金，根据止损距离计算仓位
                    risk_pct = 0.01  # 每笔风险1%
                    sl_distance = abs(signal.get('stoploss', 0) - price)
                    if sl_distance > 0:
                        risk_amount = capital * risk_pct
                        position_size = risk_amount / sl_distance
                    else:
                        position_size = 1.0
                elif size_mode == 'atr_kelly' and atr > 0:
                    # 简化凯利: 根据历史胜率和盈亏比动态调整
                    # 用近20笔交易统计（简化版用固定系数）
                    win_rate_est = 0.45  # 预估胜率
                    avg_win = signal.get('takeprofit', price) - price
                    avg_loss = abs(price - signal.get('stoploss', price))
                    if avg_loss > 0:
                        payoff = avg_win / avg_loss
                        kelly = (win_rate_est * payoff - (1 - win_rate_est)) / payoff
                        kelly = max(0.1, min(kelly * 0.5, 0.25))  # 半凯利，上限25%
                        risk_amount = capital * kelly
                        sl_distance = abs(signal.get('stoploss', 0) - price)
                        position_size = risk_amount / sl_distance if sl_distance > 0 else 1.0
                    else:
                        position_size = 1.0
                else:
                    position_size = 1.0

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

            if position_side == 'long':
                if stoploss is not None and low <= stoploss:
                    close_price = stoploss; close_reason = 'SL'; closed = True
                elif takeprofit is not None and high >= takeprofit:
                    close_price = takeprofit; close_reason = 'TP'; closed = True
            elif position_side == 'short':
                if stoploss is not None and high >= stoploss:
                    close_price = stoploss; close_reason = 'SL'; closed = True
                elif takeprofit is not None and low <= takeprofit:
                    close_price = takeprofit; close_reason = 'TP'; closed = True

            if not closed:
                pos_info = {
                    'side': position_side,
                    'entry_price': entry_price,
                    'entry_time': str(df.iloc[entry_idx]['timestamp']),
                }
                exit_sig = strategy.generate_exit_signal(df_slice, pos_info)
                if exit_sig.get('should_exit', False):
                    close_price = price; close_reason = exit_sig.get('reason', 'exit'); closed = True

            bars_held = i - entry_idx
            if not closed and bars_held >= max_bars_held:
                close_price = price; close_reason = f'Timeout'; closed = True

            if closed:
                if position_side == 'long':
                    pnl_pct_raw = (close_price - entry_price) / entry_price * 100
                else:
                    pnl_pct_raw = (entry_price - close_price) / entry_price * 100

                # 动态仓位: 实际盈亏 = 百分比 * 仓位倍数
                pnl_pct = (pnl_pct_raw * position_size) - fee_pct * 200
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
                    'size': round(position_size, 3),
                })

                in_position = False
                position_side = None
                stoploss = None
                takeprofit = None

        result.equity_curve.append(capital)

    return result

import pandas as pd

# 用最佳参数跑3种仓位模式
best_strat = ScalpSwingStrategy(**best_params)

size_modes = [
    ('fixed', 'Fixed (100%)', {}),
    ('atr_risk', 'ATR-Risk (1% per trade)', {}),
    ('atr_kelly', 'Kelly (half-kelly)', {}),
]

size_results = []
for mode_key, mode_name, _ in size_modes:
    t0 = time.time()
    r = run_backtest_dynamic_size(
        ScalpSwingStrategy(**best_params), df.copy(), multi_tf_df=multi,
        initial_capital=INITIAL, size_mode=mode_key, max_bars_held=48
    )
    size_results.append((mode_name, r))
    pf = f"{r.profit_factor:.2f}" if r.profit_factor != float('inf') else "INF"
    avg_size = np.mean([t.get('size', 1.0) for t in r.trades]) if r.trades else 1.0
    p(f"  {mode_name:25s} {r.total_trades:3d}T WR:{r.win_rate:4.0f}% "
      f"PnL:{r.total_pnl_pct:+6.1f}% ${r.final_capital:7.2f} "
      f"DD:{r.max_drawdown_pct:5.1f}% PF:{pf} "
      f"AvgSize:{avg_size:.2f}x ({time.time()-t0:.0f}s)")

# =============================================
# 3. ScalpSwing + 轻量过滤器
# =============================================
p(f"\n{'='*70}")
p("  PHASE 3: ScalpSwing + Light Filters")
p(f"{'='*70}")

light_pipeline = FilterPipeline([
    VolatilityFilter(atr_period=14, lookback=100, low_pct=10, high_pct=95),  # 放宽
    VolumeFilter(period=20, threshold=0.5),  # 放宽
])
# 注意: 不加SessionFilter和TrendAlignFilter，允许全天+多空

for name, r, params in scan_results[:3]:  # Top 3
    t0 = time.time()
    strat = ScalpSwingStrategy(**params)
    try:
        r2 = run_backtest(strat, df.copy(), multi_tf_df=multi,
                          initial_capital=INITIAL, filter_pipeline=light_pipeline, max_bars_held=48)
        pf = f"{r2.profit_factor:.2f}" if r2.profit_factor != float('inf') else "INF"
        p(f"  {name:20s}+F {r2.total_trades:3d}T WR:{r2.win_rate:4.0f}% "
          f"PnL:{r2.total_pnl_pct:+6.1f}% ${r2.final_capital:7.2f} "
          f"DD:{r2.max_drawdown_pct:5.1f}% PF:{pf} Blk:{r2._filters_blocked} ({time.time()-t0:.0f}s)")
    except Exception as e:
        p(f"  {name:20s}+F ERROR: {e}")

# =============================================
# 4. 与旧策略对比
# =============================================
p(f"\n{'='*70}")
p("  PHASE 4: ScalpSwing vs Old Strategies")
p(f"{'='*70}")

old_strats = [
    TrendFollowStrategy(ema_fast=15, ema_slow=21, adx_threshold=20, sl_atr_mult=2.0, tp_atr_mult=4.0),
    BreakoutStrategy(dc_period=30, vol_threshold=0.8, sl_atr_mult=1.5, tp_atr_mult=3.0),
]

for strat in old_strats:
    t0 = time.time()
    r = run_backtest(strat, df.copy(), multi_tf_df=multi, initial_capital=INITIAL)
    pf = f"{r.profit_factor:.2f}" if r.profit_factor != float('inf') else "INF"
    p(f"  {strat.name:20s} {r.total_trades:3d}T WR:{r.win_rate:4.0f}% "
      f"PnL:{r.total_pnl_pct:+6.1f}% ${r.final_capital:7.2f} "
      f"DD:{r.max_drawdown_pct:5.1f}% PF:{pf} ({time.time()-t0:.0f}s)")

# =============================================
# 5. 综合排名
# =============================================
p(f"\n{'='*70}")
p(f"  FINAL RANKING (Initial: ${INITIAL})")
p(f"{'='*70}")

all_r = [(name, r) for name, r, _ in scan_results] + [(name, r) for name, r in size_results]
all_r.sort(key=lambda x: x[1].final_capital, reverse=True)

p(f"\n{'#':^4}| {'Config':^25} | {'Trades':^6} | {'Win%':^6} | {'AvgW%':^6} | {'AvgL%':^6} | "
  f"{'PF':^5} | {'PnL%':^7} | {'Final':^10} | {'DD':^6} | {'Sharpe':^6}")
p("-" * 110)

for rank, (name, r) in enumerate(all_r, 1):
    medal = {1: "[1st]", 2: "[2nd]", 3: "[3rd]"}.get(rank, f" [{rank}]")
    pf = f"{r.profit_factor:.2f}" if r.profit_factor != float('inf') else " INF"
    p(f"{medal:^5}| {name:^25} | {r.total_trades:^6} | "
      f"{r.win_rate:^5.1f}% | {r.avg_win_pct:^+5.2f}% | {r.avg_loss_pct:^+5.2f}% | "
      f"{pf:^5} | {r.total_pnl_pct:^+6.2f}% | ${r.final_capital:^9.2f} | "
      f"{r.max_drawdown_pct:^5.1f}% | {r.sharpe_ratio:^5.2f}")

p("-" * 110)

# Top 3 详细交易日志
for rank in range(min(3, len(all_r))):
    name, r = all_r[rank]
    medal = {0: "[1st]", 1: "[2nd]", 2: "[3rd]"}.get(rank, f"[{rank+1}]")
    p(f"\n{medal} {name}")
    p(f"   ${INITIAL:.2f} -> ${r.final_capital:.2f} (PnL: ${r.total_pnl_usd:+.2f}, {r.total_pnl_pct:+.2f}%)")
    p(f"   WR:{r.win_rate:.1f}%  PF:{r.profit_factor:.2f}  Sharpe:{r.sharpe_ratio:.2f}  DD:{r.max_drawdown_pct:.2f}%")
    p(f"   Long:{r.long_trades}  Short:{r.short_trades}  AvgHold:{r.avg_holding_bars:.1f}h")

    if r.trades:
        p(f"   Last 20 trades:")
        p(f"   {'Side':^5}| {'Entry':^14}| {'Entry$':^9}| {'Exit$':^9}| {'PnL%':^7}| {'Bars':^4}| {'Size':^5}| Reason")
        for t in r.trades[-20:]:
            side = "LONG" if t['side'] == 'long' else "SHORT"
            entry_ts = pd.to_datetime(t['entry_time']).strftime('%m-%d %H:%M')
            pnl_mark = "+" if t['pnl_pct'] > 0 else ""
            sz = t.get('size', 1.0)
            p(f"   {side:^5}| {entry_ts:^14}| {t['entry_price']:^9.1f}| "
              f"{t['exit_price']:^9.1f}| {pnl_mark}{t['pnl_pct']:^6.2f}%| "
              f"{t['bars_held']:^4}| {sz:^5.2f}| {t['reason'][:25]}")

profitable = sum(1 for _, r in all_r if r.total_pnl_usd > 0)
p(f"\n{'='*70}")
p(f"  SUMMARY: {profitable}/{len(all_r)} configs profitable")
if all_r:
    p(f"  Best: ${all_r[0][1].final_capital:.2f} ({all_r[0][1].total_pnl_pct:+.2f}%) - {all_r[0][0]}")
    p(f"  Worst: ${all_r[-1][1].final_capital:.2f} ({all_r[-1][1].total_pnl_pct:+.2f}%)")
p(f"{'='*70}")

F.close()
p(f"\nResult saved to {OUT}")
