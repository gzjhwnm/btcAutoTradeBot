"""
backtest_trend_500u.py - 趋势单回测 (500U初始资金)

核心思路: 增加盈亏比，让利润奔跑
- 无固定止盈，只靠追踪止损和趋势反转出场
- 宽止损(3-4 ATR)给足呼吸空间
- 追踪止损: 利润超过1ATR后启动，回撤2ATR出场
- 延长最大持仓到168bars(7天)
"""

import os
import sys
import time
import logging
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Any, Dict, List, Optional

# 确保能导入项目模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fetch_data import get_or_fetch
from strategies.trend_follow import TrendFollowStrategy
from strategies.breakout import BreakoutStrategy


def load_multi_tf_data(days: int = 200) -> Dict[str, pd.DataFrame]:
    df_1h = get_or_fetch(days=days)
    df_4h = df_1h.copy()
    df_4h['timestamp'] = pd.to_datetime(df_4h['timestamp'])
    df_4h = df_4h.set_index('timestamp').resample('4h').agg({
        'open': 'first', 'high': 'max', 'low': 'min',
        'close': 'last', 'volume': 'sum',
    }).dropna().reset_index()
    return df_1h, {'4h': df_4h}


def run_trend_backtest(
    strategy,
    df: pd.DataFrame,
    multi_tf_df: Optional[Dict[str, pd.DataFrame]] = None,
    initial_capital: float = 500.0,
    fee_pct: float = 0.001,
    max_bars_held: int = 168,
    start_skip: int = 80,
    trailing_stop_atr: float = 2.0,
    trailing_activate_atr: float = 1.5,
    use_fixed_tp: bool = False,
) -> dict:
    """
    趋势单回测引擎 - 支持追踪止损

    Args:
        trailing_stop_atr: 追踪止损距离(ATR倍数)
        trailing_activate_atr: 利润达到多少ATR后激活追踪止损
        use_fixed_tp: 是否使用固定止盈(否则只靠追踪+趋势反转出场)
    """
    df = strategy.calculate_indicators(df.copy())
    if len(df) <= start_skip:
        return _empty_result(strategy.name, initial_capital)

    # 预计算 multi_tf searchsorted
    _mtf_arrays = {}
    if multi_tf_df:
        for tf_name, tf_df_full in multi_tf_df.items():
            _mtf_arrays[tf_name] = pd.to_datetime(tf_df_full['timestamp']).astype('int64').values

    capital = initial_capital
    trades = []
    equity_curve = [capital]

    in_position = False
    position_side = None
    entry_price = 0.0
    entry_idx = 0
    stoploss = None
    takeprofit = None
    trailing_sl = None
    trailing_active = False
    atr_at_entry = 0.0
    entry_reason = ''

    # 预计算ATR序列
    atr_series = df['atr14'].values if 'atr14' in df.columns else None

    for i in range(start_skip, len(df)):
        current_bar = df.iloc[i]
        price = current_bar['close']
        high = current_bar['high']
        low = current_bar['low']

        df_slice = df.iloc[:i + 1].copy()

        # multi_tf slice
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
                in_position = True
                position_side = signal['signal']
                entry_price = price
                entry_idx = i
                stoploss = signal.get('stoploss')
                takeprofit = signal.get('takeprofit') if use_fixed_tp else None
                trailing_sl = None
                trailing_active = False
                atr_at_entry = atr_series[i] if atr_series is not None else 0
                entry_reason = signal.get('reason', '')
        else:
            closed = False
            close_reason = ''
            close_price = price

            current_atr = atr_series[i] if atr_series is not None else atr_at_entry

            # ===== 追踪止损逻辑 =====
            if trailing_activate_atr > 0 and current_atr > 0:
                if position_side == 'long':
                    profit_atr = (price - entry_price) / current_atr
                else:
                    profit_atr = (entry_price - price) / current_atr

                if profit_atr >= trailing_activate_atr:
                    if not trailing_active:
                        trailing_active = True
                    # 更新追踪止损
                    if position_side == 'long':
                        new_trailing = price - trailing_stop_atr * current_atr
                        trailing_sl = max(trailing_sl, new_trailing) if trailing_sl else new_trailing
                    else:
                        new_trailing = price + trailing_stop_atr * current_atr
                        trailing_sl = min(trailing_sl, new_trailing) if trailing_sl else new_trailing

            # ===== 止损检查 (固定止损 OR 追踪止损，取更优) =====
            effective_sl = stoploss
            if trailing_active and trailing_sl is not None:
                if position_side == 'long':
                    effective_sl = max(stoploss, trailing_sl) if stoploss else trailing_sl
                else:
                    effective_sl = min(stoploss, trailing_sl) if stoploss else trailing_sl

            if position_side == 'long':
                if effective_sl and low <= effective_sl:
                    close_price = effective_sl
                    close_reason = '追踪止损' if (trailing_active and trailing_sl and low <= trailing_sl) else '固定止损'
                    closed = True
                elif takeprofit and high >= takeprofit:
                    close_price = takeprofit
                    close_reason = '止盈'
                    closed = True
            elif position_side == 'short':
                if effective_sl and high >= effective_sl:
                    close_price = effective_sl
                    close_reason = '追踪止损' if (trailing_active and trailing_sl and high >= trailing_sl) else '固定止损'
                    closed = True
                elif takeprofit and low <= takeprofit:
                    close_price = takeprofit
                    close_reason = '止盈'
                    closed = True

            # ===== 策略出场(趋势反转) =====
            if not closed:
                pos_info = {
                    'side': position_side,
                    'entry_price': entry_price,
                    'entry_time': str(df.iloc[entry_idx]['timestamp']),
                }
                exit_sig = strategy.generate_exit_signal(df_slice, pos_info)
                if exit_sig.get('should_exit', False):
                    close_price = price
                    close_reason = exit_sig.get('reason', '趋势反转出场')
                    closed = True

            # ===== 超时出场 =====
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

                trades.append({
                    'side': position_side,
                    'entry_time': df.iloc[entry_idx]['timestamp'],
                    'exit_time': df.iloc[i]['timestamp'],
                    'entry_price': round(entry_price, 2),
                    'exit_price': round(close_price, 2),
                    'pnl_pct': round(pnl_pct, 4),
                    'pnl_usd': round(initial_capital * (capital / initial_capital - 1) * (capital / (capital / (1 + pnl_pct/100))) if False else round(pnl_pct / 100 * capital / (1 + pnl_pct/100), 2), 2),
                    'reason': close_reason,
                    'entry_reason': entry_reason,
                    'bars_held': bars_held,
                })

                in_position = False
                position_side = None
                stoploss = None
                takeprofit = None
                trailing_sl = None
                trailing_active = False

        equity_curve.append(capital)

    # 计算统计指标
    if not trades:
        return _empty_result(strategy.name, initial_capital)

    wins = [t for t in trades if t['pnl_pct'] > 0]
    losses = [t for t in trades if t['pnl_pct'] <= 0]
    total_wins = sum(t['pnl_pct'] for t in wins)
    total_losses = abs(sum(t['pnl_pct'] for t in losses))

    # 最大回撤
    peak = equity_curve[0]
    max_dd = 0
    for eq in equity_curve:
        if eq > peak:
            peak = eq
        dd = (peak - eq) / peak * 100
        max_dd = max(max_dd, dd)

    # Sharpe
    returns = pd.Series(equity_curve).pct_change().dropna()
    sharpe = (returns.mean() / returns.std() * np.sqrt(8760)) if returns.std() > 0 else 0

    # 盈亏比
    avg_win = np.mean([t['pnl_pct'] for t in wins]) if wins else 0
    avg_loss = np.mean([t['pnl_pct'] for t in losses]) if losses else -0.01
    reward_risk = abs(avg_win / avg_loss) if avg_loss != 0 else 0

    # 出场原因统计
    exit_reasons = {}
    for t in trades:
        k = t['reason'].split('|')[0].strip()
        exit_reasons[k] = exit_reasons.get(k, 0) + 1

    return {
        'name': strategy.name,
        'initial': initial_capital,
        'final': round(capital, 2),
        'total_pnl_pct': round(sum(t['pnl_pct'] for t in trades), 2),
        'total_pnl_usd': round(capital - initial_capital, 2),
        'trades': len(trades),
        'wins': len(wins),
        'losses': len(losses),
        'win_rate': round(len(wins) / len(trades) * 100, 1),
        'avg_win_pct': round(avg_win, 2),
        'avg_loss_pct': round(avg_loss, 2),
        'reward_risk': round(reward_risk, 2),
        'profit_factor': round(total_wins / total_losses, 2) if total_losses > 0 else 999,
        'max_dd': round(max_dd, 1),
        'sharpe': round(sharpe, 2),
        'avg_bars': round(np.mean([t['bars_held'] for t in trades]), 1),
        'long_trades': sum(1 for t in trades if t['side'] == 'long'),
        'short_trades': sum(1 for t in trades if t['side'] == 'short'),
        'exit_reasons': exit_reasons,
        'trades_list': trades,
        'equity_curve': equity_curve,
    }


def _empty_result(name, initial):
    return {
        'name': name, 'initial': initial, 'final': initial,
        'total_pnl_pct': 0, 'total_pnl_usd': 0, 'trades': 0,
        'wins': 0, 'losses': 0, 'win_rate': 0, 'avg_win_pct': 0,
        'avg_loss_pct': 0, 'reward_risk': 0, 'profit_factor': 0,
        'max_dd': 0, 'sharpe': 0, 'avg_bars': 0,
        'long_trades': 0, 'short_trades': 0,
        'exit_reasons': {}, 'trades_list': [], 'equity_curve': [initial],
    }


def print_result(r, rank=''):
    medal = rank if rank else ''
    print(
        f"  {medal} {r['name']:<22} | {r['trades']:>3} trades | "
        f"WR:{r['win_rate']:>5.1f}% | R:R:{r['reward_risk']:>4.2f} | "
        f"PF:{r['profit_factor']:>5.2f} | "
        f"PnL:{r['total_pnl_pct']:>+7.2f}% (${r['total_pnl_usd']:>+8.2f}) | "
        f"Final:${r['final']:>9.2f} | DD:{r['max_dd']:>5.1f}% | "
        f"AvgHold:{r['avg_bars']:>5.1f}h"
    )
    print(f"     AvgW:+{r['avg_win_pct']:.2f}%  AvgL:{r['avg_loss_pct']:.2f}%  "
          f"Sharpe:{r['sharpe']:.2f}  L/S:{r['long_trades']}/{r['short_trades']}")
    print(f"     Exits: {r['exit_reasons']}")


def main():
    logging.basicConfig(level=logging.WARNING)

    INITIAL = 500.0

    print("=" * 90)
    print("  趋势单回测 - 500U | 核心目标: 高盈亏比 + 让利润奔跑")
    print("=" * 90)

    # 加载数据
    print("\nLoading BTC/USDT 1h data...")
    df, multi_tf = load_multi_tf_data(days=200)
    print(f"  1h: {len(df)} bars  {df['timestamp'].iloc[0]} ~ {df['timestamp'].iloc[-1]}")
    print(f"  4h: {len(multi_tf['4h'])} bars")

    # ================================================================
    # 方案1: 不同止损宽度的趋势跟踪 (无固定止盈，追踪止损出场)
    # ================================================================
    print("\n" + "=" * 90)
    print("  方案1: 趋势跟踪 (EMA交叉) - 无固定止盈 + 追踪止损")
    print("=" * 90)

    trend_configs = [
        # (ema_f, ema_s, adx, sl_mult, trail_atr, trail_activate, max_bars, desc)
        (15, 21, 20, 3.0, 2.0, 1.5, 168, 'SL3-Trail2-Activate1.5-7d'),
        (15, 21, 20, 3.0, 2.5, 2.0, 168, 'SL3-Trail2.5-Activate2-7d'),
        (15, 21, 20, 4.0, 2.5, 2.0, 168, 'SL4-Trail2.5-Activate2-7d'),
        (15, 21, 20, 4.0, 3.0, 2.0, 168, 'SL4-Trail3-Activate2-7d'),
        (15, 21, 20, 3.0, 2.0, 1.0, 168, 'SL3-Trail2-Activate1-7d'),
        (15, 21, 20, 3.0, 2.0, 1.5, 120, 'SL3-Trail2-Activate1.5-5d'),
        (15, 26, 20, 3.0, 2.0, 1.5, 168, 'SL3-Trail2-EMA26-7d'),
        (15, 21, 25, 3.0, 2.0, 1.5, 168, 'SL3-Trail2-ADX25-7d'),
        (15, 21, 20, 3.0, 1.5, 1.0, 168, 'SL3-Trail1.5-Activate1-7d'),
        (15, 21, 20, 2.5, 2.0, 1.5, 168, 'SL2.5-Trail2-Activate1.5-7d'),
    ]

    results_trend = []
    for ema_f, ema_s, adx, sl_m, trail, activate, max_b, desc in trend_configs:
        strat = TrendFollowStrategy(
            ema_fast=ema_f, ema_slow=ema_s, adx_threshold=adx,
            sl_atr_mult=sl_m, tp_atr_mult=10.0,  # tp设很大相当于无固定止盈
        )
        t0 = time.time()
        r = run_trend_backtest(
            strat, df.copy(), multi_tf_df=multi_tf,
            initial_capital=INITIAL,
            max_bars_held=max_b,
            trailing_stop_atr=trail,
            trailing_activate_atr=activate,
            use_fixed_tp=False,
        )
        r['name'] = f"Trend-{desc}"
        results_trend.append(r)
        print(f"  [{desc}] {r['trades']:>3}t WR:{r['win_rate']:>5.1f}% "
              f"R:R:{r['reward_risk']:>4.2f} PF:{r['profit_factor']:>5.2f} "
              f"PnL:{r['total_pnl_pct']:>+7.2f}% (${r['total_pnl_usd']:>+7.2f}) "
              f"DD:{r['max_dd']:>5.1f}% Hold:{r['avg_bars']:>5.1f}h "
              f"({time.time()-t0:.1f}s)")

    # ================================================================
    # 方案2: 突破策略 (无固定止盈，追踪止损出场)
    # ================================================================
    print("\n" + "=" * 90)
    print("  方案2: 突破策略 (Donchian) - 无固定止盈 + 追踪止损")
    print("=" * 90)

    breakout_configs = [
        # (dc_period, vol_th, sl_mult, trail_atr, trail_activate, max_bars, desc)
        (30, 0.8, 3.0, 2.0, 1.5, 168, 'DC30-SL3-Trail2-7d'),
        (30, 0.8, 3.0, 2.5, 2.0, 168, 'DC30-SL3-Trail2.5-7d'),
        (30, 0.8, 4.0, 2.5, 2.0, 168, 'DC30-SL4-Trail2.5-7d'),
        (20, 0.8, 3.0, 2.0, 1.5, 168, 'DC20-SL3-Trail2-7d'),
        (30, 0.8, 3.0, 2.0, 1.5, 120, 'DC30-SL3-Trail2-5d'),
        (30, 0.8, 3.0, 2.0, 1.0, 168, 'DC30-SL3-Trail2-Act1-7d'),
        (40, 0.8, 3.0, 2.5, 2.0, 168, 'DC40-SL3-Trail2.5-7d'),
        (30, 1.0, 3.0, 2.0, 1.5, 168, 'DC30-SL3-Trail2-Vol1-7d'),
    ]

    results_breakout = []
    for dc, vol, sl_m, trail, activate, max_b, desc in breakout_configs:
        strat = BreakoutStrategy(
            dc_period=dc, vol_threshold=vol,
            sl_atr_mult=sl_m, tp_atr_mult=10.0,
        )
        t0 = time.time()
        r = run_trend_backtest(
            strat, df.copy(), multi_tf_df=multi_tf,
            initial_capital=INITIAL,
            max_bars_held=max_b,
            trailing_stop_atr=trail,
            trailing_activate_atr=activate,
            use_fixed_tp=False,
        )
        r['name'] = f"Break-{desc}"
        results_breakout.append(r)
        print(f"  [{desc}] {r['trades']:>3}t WR:{r['win_rate']:>5.1f}% "
              f"R:R:{r['reward_risk']:>4.2f} PF:{r['profit_factor']:>5.2f} "
              f"PnL:{r['total_pnl_pct']:>+7.2f}% (${r['total_pnl_usd']:>+7.2f}) "
              f"DD:{r['max_dd']:>5.1f}% Hold:{r['avg_bars']:>5.1f}h "
              f"({time.time()-t0:.1f}s)")

    # ================================================================
    # 方案3: 对比 - 有固定止盈 vs 无固定止盈 (原版 vs 趋势版)
    # ================================================================
    print("\n" + "=" * 90)
    print("  方案3: 对比 - 固定止盈 vs 追踪止损 (同样参数)")
    print("=" * 90)

    compare_pairs = [
        ('TrendFollow', {'ema_fast': 15, 'ema_slow': 21, 'adx_threshold': 20,
                         'sl_atr_mult': 2.0, 'tp_atr_mult': 4.0}),
        ('Breakout', {'dc_period': 30, 'vol_threshold': 0.8,
                      'sl_atr_mult': 1.5, 'tp_atr_mult': 3.0}),
    ]

    results_compare = []
    for strat_name, params in compare_pairs:
        cls = TrendFollowStrategy if strat_name == 'TrendFollow' else BreakoutStrategy
        strat = cls(**params)

        # 固定止盈版
        r_fixed = run_trend_backtest(
            strat, df.copy(), multi_tf_df=multi_tf,
            initial_capital=INITIAL, use_fixed_tp=True,
            trailing_stop_atr=0, trailing_activate_atr=999,
        )
        r_fixed['name'] = f"{strat_name}-固定止盈"
        results_compare.append(r_fixed)

        # 追踪止损版
        strat2 = cls(**{**params, 'tp_atr_mult': 10.0, 'sl_atr_mult': 3.0})
        r_trail = run_trend_backtest(
            strat2, df.copy(), multi_tf_df=multi_tf,
            initial_capital=INITIAL, use_fixed_tp=False,
            trailing_stop_atr=2.0, trailing_activate_atr=1.5,
            max_bars_held=168,
        )
        r_trail['name'] = f"{strat_name}-追踪止损"
        results_compare.append(r_trail)

        print(f"\n  {strat_name}:")
        print(f"    固定止盈: {r_fixed['trades']:>3}t WR:{r_fixed['win_rate']:>5.1f}% "
              f"R:R:{r_fixed['reward_risk']:>4.2f} PF:{r_fixed['profit_factor']:>5.2f} "
              f"PnL:{r_fixed['total_pnl_pct']:>+7.2f}% DD:{r_fixed['max_dd']:>5.1f}% "
              f"AvgHold:{r_fixed['avg_bars']:>5.1f}h")
        print(f"    追踪止损: {r_trail['trades']:>3}t WR:{r_trail['win_rate']:>5.1f}% "
              f"R:R:{r_trail['reward_risk']:>4.2f} PF:{r_trail['profit_factor']:>5.2f} "
              f"PnL:{r_trail['total_pnl_pct']:>+7.2f}% DD:{r_trail['max_dd']:>5.1f}% "
              f"AvgHold:{r_trail['avg_bars']:>5.1f}h")
        print(f"    盈亏比提升: {r_trail['reward_risk']/r_fixed['reward_risk']:.2f}x" if r_fixed['reward_risk'] > 0 else "")

    # ================================================================
    # 总冠军排名
    # ================================================================
    print("\n" + "=" * 90)
    print("  总冠军排名 (500U)")
    print("=" * 90)

    all_results = results_trend + results_breakout + results_compare
    all_results.sort(key=lambda r: r['final'], reverse=True)

    print(f"\n{'Rank':<5} | {'Strategy':<24} | {'Trades':>5} | {'Win%':>6} | "
          f"{'R:R':>5} | {'PF':>5} | {'PnL%':>8} | {'PnL$':>9} | "
          f"{'Final':>10} | {'DD':>5} | {'Hold':>5}")
    print("-" * 120)

    for rank, r in enumerate(all_results[:15], 1):
        medal = {1: "🥇", 2: "🥈", 3: "🥉"}.get(rank, f" {rank}")
        print(f"  {medal:<4} | {r['name']:<24} | {r['trades']:>5} | "
              f"{r['win_rate']:>5.1f}% | {r['reward_risk']:>5.2f} | "
              f"{r['profit_factor']:>5.2f} | {r['total_pnl_pct']:>+7.2f}% | "
              f"${r['total_pnl_usd']:>+8.2f} | ${r['final']:>9.2f} | "
              f"{r['max_dd']:>5.1f}% | {r['avg_bars']:>4.1f}h")

    # 冠军详情
    if all_results:
        best = all_results[0]
        print(f"\n{'='*90}")
        print(f"  🏆 冠军: {best['name']}")
        print(f"     初始: ${best['initial']:.0f}  →  最终: ${best['final']:.2f}  "
              f"({best['total_pnl_pct']:+.2f}%, ${best['total_pnl_usd']:+.2f})")
        print(f"     交易: {best['trades']}笔  胜率: {best['win_rate']}%  "
              f"盈亏比: {best['reward_risk']}  PF: {best['profit_factor']}")
        print(f"     最大回撤: {best['max_dd']}%  Sharpe: {best['sharpe']}  "
              f"平均持仓: {best['avg_bars']}h")
        print(f"     出场方式: {best['exit_reasons']}")

        # 最近交易明细
        if best['trades_list']:
            print(f"\n  最近15笔交易:")
            print(f"  {'Side':<5} | {'Entry':<16} | {'Entry$':>10} | {'Exit$':>10} | "
                  f"{'PnL%':>7} | {'Bars':>5} | Exit Reason")
            print(f"  {'-'*90}")
            for t in best['trades_list'][-15:]:
                side = "LONG " if t['side'] == 'long' else "SHORT"
                entry_ts = pd.to_datetime(t['entry_time']).strftime('%m-%d %H:%M')
                pnl_mark = "+" if t['pnl_pct'] > 0 else ""
                print(f"  {side:<5} | {entry_ts:<16} | {t['entry_price']:>10.1f} | "
                      f"{t['exit_price']:>10.1f} | {pnl_mark}{t['pnl_pct']:>6.2f}% | "
                      f"{t['bars_held']:>5} | {t['reason'][:35]}")

        # 权益曲线摘要
        eq = best['equity_curve']
        peak = max(eq)
        trough = min(eq)
        print(f"\n  权益曲线: Peak=${peak:.2f}  Trough=${trough:.2f}  "
              f"Range=${peak-trough:.2f}")

    print(f"\n{'='*90}")
    print(f"  回测完成: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*90}")


if __name__ == '__main__':
    main()
