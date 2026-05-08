"""
backtest_trend_500u_v2.py - 趋势单回测V2

核心改进:
1. 固定止盈提高到6-10 ATR (给趋势更多空间)
2. 追踪止损改为: 利润>2ATR后，用EMA作为追踪止损(更平滑)
3. 趋势反转出场改为延迟确认(等2根bar确认)
4. 加入仓位管理: 趋势强时持仓更久
"""

import os
import sys
import time
import logging
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fetch_data import get_or_fetch
from strategies.trend_follow import TrendFollowStrategy
from strategies.breakout import BreakoutStrategy


def load_multi_tf_data(days: int = 200):
    df_1h = get_or_fetch(days=days)
    df_4h = df_1h.copy()
    df_4h['timestamp'] = pd.to_datetime(df_4h['timestamp'])
    df_4h = df_4h.set_index('timestamp').resample('4h').agg({
        'open': 'first', 'high': 'max', 'low': 'min',
        'close': 'last', 'volume': 'sum',
    }).dropna().reset_index()
    return df_1h, {'4h': df_4h}


def run_trend_backtest_v2(
    strategy,
    df: pd.DataFrame,
    multi_tf_df: Optional[Dict[str, pd.DataFrame]] = None,
    initial_capital: float = 500.0,
    fee_pct: float = 0.001,
    max_bars_held: int = 168,
    start_skip: int = 80,
    # 出场模式: 'fixed_tp' | 'trailing_ema' | 'trailing_atr' | 'mixed'
    exit_mode: str = 'mixed',
    tp_atr_mult: float = 8.0,       # 固定止盈 (ATR倍数)
    sl_atr_mult: float = 3.0,        # 初始止损
    trail_ema_period: int = 8,       # EMA追踪止损周期
    trail_activate_pct: float = 1.5, # 利润达到多少ATR后激活追踪
    exit_confirm_bars: int = 2,      # 趋势反转确认bar数
) -> dict:
    """
    趋势单回测V2

    出场模式:
    - fixed_tp: 固定止损+大止盈 (简单)
    - trailing_ema: EMA追踪止损 (利润>阈值后，价格跌破EMA_N出场)
    - trailing_atr: ATR追踪止损 (利润>阈值后，回撤N ATR出场)
    - mixed: 固定止损 + 大止盈 + EMA追踪止损 + 趋势反转确认
    """
    df = strategy.calculate_indicators(df.copy())
    if len(df) <= start_skip:
        return _empty_result(strategy.name, initial_capital)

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
    trailing_active = False
    atr_at_entry = 0.0
    entry_reason = ''
    exit_confirm_count = 0

    atr_series = df['atr14'].values if 'atr14' in df.columns else None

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
                in_position = True
                position_side = signal['signal']
                entry_price = price
                entry_idx = i
                atr_at_entry = atr_series[i] if atr_series is not None else 0
                entry_reason = signal.get('reason', '')

                # 计算止损止盈
                atr = atr_at_entry
                if position_side == 'long':
                    stoploss = price - sl_atr_mult * atr
                    if exit_mode in ('fixed_tp', 'mixed'):
                        takeprofit = price + tp_atr_mult * atr
                    else:
                        takeprofit = None
                else:
                    stoploss = price + sl_atr_mult * atr
                    if exit_mode in ('fixed_tp', 'mixed'):
                        takeprofit = price - tp_atr_mult * atr
                    else:
                        takeprofit = None

                trailing_active = False
                exit_confirm_count = 0
        else:
            closed = False
            close_reason = ''
            close_price = price

            current_atr = atr_series[i] if atr_series is not None else atr_at_entry
            bars_held = i - entry_idx

            # ===== 1. 固定止损 =====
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

            # ===== 2. EMA追踪止损 =====
            if not closed and exit_mode in ('trailing_ema', 'mixed'):
                if current_atr > 0:
                    profit_atr = (price - entry_price) / current_atr if position_side == 'long' else (entry_price - price) / current_atr

                    if profit_atr >= trail_activate_pct:
                        trailing_active = True

                if trailing_active:
                    # 计算追踪EMA
                    trail_ema = df_slice['close'].ewm(span=trail_ema_period, adjust=False).mean().iloc[-1]
                    prev_trail_ema = df_slice['close'].ewm(span=trail_ema_period, adjust=False).mean().iloc[-2] if len(df_slice) >= 2 else trail_ema

                    if position_side == 'long':
                        # 价格跌破EMA + EMA在下降
                        if price < trail_ema and trail_ema < prev_trail_ema:
                            close_price = price
                            close_reason = f'EMA{trail_ema_period}追踪'
                            closed = True
                    elif position_side == 'short':
                        # 价格涨破EMA + EMA在上升
                        if price > trail_ema and trail_ema > prev_trail_ema:
                            close_price = price
                            close_reason = f'EMA{trail_ema_period}追踪'
                            closed = True

            # ===== 3. ATR追踪止损 =====
            if not closed and exit_mode == 'trailing_atr':
                if current_atr > 0:
                    profit_atr = (price - entry_price) / current_atr if position_side == 'long' else (entry_price - price) / current_atr

                    if profit_atr >= trail_activate_pct:
                        # 用固定比例回撤作为追踪
                        trail_distance = 2.0 * current_atr  # 回撤2ATR出场
                        if position_side == 'long':
                            trail_sl = price - trail_distance
                            if low <= trail_sl:
                                close_price = trail_sl
                                close_reason = 'ATR追踪'
                                closed = True
                        elif position_side == 'short':
                            trail_sl = price + trail_distance
                            if high >= trail_sl:
                                close_price = trail_sl
                                close_reason = 'ATR追踪'
                                closed = True

            # ===== 4. 趋势反转出场(带确认) =====
            if not closed:
                pos_info = {
                    'side': position_side,
                    'entry_price': entry_price,
                    'entry_time': str(df.iloc[entry_idx]['timestamp']),
                }
                exit_sig = strategy.generate_exit_signal(df_slice, pos_info)
                if exit_sig.get('should_exit', False):
                    exit_confirm_count += 1
                    if exit_confirm_count >= exit_confirm_bars:
                        close_price = price
                        close_reason = f'{exit_sig.get("reason", "趋势反转")}(确认{exit_confirm_bars}bar)'
                        closed = True
                else:
                    exit_confirm_count = 0

            # ===== 5. 超时出场 =====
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
                    'reason': close_reason,
                    'entry_reason': entry_reason,
                    'bars_held': bars_held,
                    'trailing_used': trailing_active,
                })

                in_position = False
                position_side = None
                stoploss = None
                takeprofit = None
                trailing_active = False
                exit_confirm_count = 0

        equity_curve.append(capital)

    return _calc_stats(strategy.name, initial_capital, trades, equity_curve)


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


def _calc_stats(name, initial, trades, equity_curve):
    if not trades:
        return _empty_result(name, initial)

    wins = [t for t in trades if t['pnl_pct'] > 0]
    losses = [t for t in trades if t['pnl_pct'] <= 0]
    total_wins = sum(t['pnl_pct'] for t in wins)
    total_losses = abs(sum(t['pnl_pct'] for t in losses))

    peak = equity_curve[0]
    max_dd = 0
    for eq in equity_curve:
        if eq > peak:
            peak = eq
        dd = (peak - eq) / peak * 100
        max_dd = max(max_dd, dd)

    returns = pd.Series(equity_curve).pct_change().dropna()
    sharpe = (returns.mean() / returns.std() * np.sqrt(8760)) if returns.std() > 0 else 0

    avg_win = np.mean([t['pnl_pct'] for t in wins]) if wins else 0
    avg_loss = np.mean([t['pnl_pct'] for t in losses]) if losses else -0.01
    reward_risk = abs(avg_win / avg_loss) if avg_loss != 0 else 0

    exit_reasons = {}
    for t in trades:
        k = t['reason'].split('(')[0].split('|')[0].strip()
        exit_reasons[k] = exit_reasons.get(k, 0) + 1

    final = equity_curve[-1]

    return {
        'name': name, 'initial': initial, 'final': round(final, 2),
        'total_pnl_pct': round(sum(t['pnl_pct'] for t in trades), 2),
        'total_pnl_usd': round(final - initial, 2),
        'trades': len(trades), 'wins': len(wins), 'losses': len(losses),
        'win_rate': round(len(wins) / len(trades) * 100, 1),
        'avg_win_pct': round(avg_win, 2),
        'avg_loss_pct': round(avg_loss, 2),
        'reward_risk': round(reward_risk, 2),
        'profit_factor': round(total_wins / total_losses, 2) if total_losses > 0 else 999,
        'max_dd': round(max_dd, 1), 'sharpe': round(sharpe, 2),
        'avg_bars': round(np.mean([t['bars_held'] for t in trades]), 1),
        'long_trades': sum(1 for t in trades if t['side'] == 'long'),
        'short_trades': sum(1 for t in trades if t['side'] == 'short'),
        'exit_reasons': exit_reasons,
        'trades_list': trades, 'equity_curve': equity_curve,
    }


def main():
    logging.basicConfig(level=logging.WARNING)
    INITIAL = 500.0

    print("=" * 95)
    print("  趋势单回测V2 - 500U | 高盈亏比 | 多种出场模式对比")
    print("=" * 95)

    print("\nLoading BTC/USDT 1h data...")
    df, multi_tf = load_multi_tf_data(days=200)
    print(f"  1h: {len(df)} bars  {df['timestamp'].iloc[0]} ~ {df['timestamp'].iloc[-1]}")
    print(f"  4h: {len(multi_tf['4h'])} bars")

    all_results = []

    # ================================================================
    # A组: TrendFollow - 固定止盈 (不同TP倍数)
    # ================================================================
    print("\n" + "=" * 95)
    print("  A组: TrendFollow - 固定止盈 (SL=3ATR, 不同TP)")
    print("=" * 95)

    tp_configs = [
        (3.0, 4.0, 'SL3-TP4'),
        (3.0, 6.0, 'SL3-TP6'),
        (3.0, 8.0, 'SL3-TP8'),
        (3.0, 10.0, 'SL3-TP10'),
        (3.0, 15.0, 'SL3-TP15'),
        (3.0, 20.0, 'SL3-TP20'),
        (4.0, 6.0, 'SL4-TP6'),
        (4.0, 8.0, 'SL4-TP8'),
        (4.0, 10.0, 'SL4-TP10'),
        (4.0, 12.0, 'SL4-TP12'),
        (4.0, 15.0, 'SL4-TP15'),
    ]

    for sl_m, tp_m, desc in tp_configs:
        strat = TrendFollowStrategy(ema_fast=15, ema_slow=21, adx_threshold=20,
                                     sl_atr_mult=sl_m, tp_atr_mult=tp_m)
        t0 = time.time()
        r = run_trend_backtest_v2(
            strat, df.copy(), multi_tf_df=multi_tf,
            initial_capital=INITIAL, max_bars_held=168,
            exit_mode='fixed_tp', sl_atr_mult=sl_m, tp_atr_mult=tp_m,
        )
        r['name'] = f"TF-{desc}"
        all_results.append(r)
        print(f"  [{desc}] {r['trades']:>3}t WR:{r['win_rate']:>5.1f}% "
              f"R:R:{r['reward_risk']:>4.2f} PF:{r['profit_factor']:>5.2f} "
              f"PnL:{r['total_pnl_pct']:>+7.2f}% (${r['total_pnl_usd']:>+7.2f}) "
              f"DD:{r['max_dd']:>5.1f}% Hold:{r['avg_bars']:>5.1f}h "
              f"{r['exit_reasons']} ({time.time()-t0:.1f}s)")

    # ================================================================
    # B组: TrendFollow - EMA追踪止损 (无固定止盈)
    # ================================================================
    print("\n" + "=" * 95)
    print("  B组: TrendFollow - EMA追踪止损 (SL=3ATR, 无固定TP)")
    print("=" * 95)

    trail_configs = [
        (3.0, 8, 1.0, 2, 'SL3-EMA8-Act1-C2'),
        (3.0, 8, 1.5, 2, 'SL3-EMA8-Act1.5-C2'),
        (3.0, 12, 1.5, 2, 'SL3-EMA12-Act1.5-C2'),
        (3.0, 12, 2.0, 2, 'SL3-EMA12-Act2-C2'),
        (3.0, 8, 1.5, 3, 'SL3-EMA8-Act1.5-C3'),
        (3.0, 12, 2.0, 3, 'SL3-EMA12-Act2-C3'),
        (4.0, 8, 1.5, 2, 'SL4-EMA8-Act1.5-C2'),
        (4.0, 12, 2.0, 2, 'SL4-EMA12-Act2-C2'),
        (3.0, 8, 1.0, 1, 'SL3-EMA8-Act1-C1'),
        (3.0, 5, 1.0, 2, 'SL3-EMA5-Act1-C2'),
    ]

    for sl_m, ema_p, act, confirm, desc in trail_configs:
        strat = TrendFollowStrategy(ema_fast=15, ema_slow=21, adx_threshold=20,
                                     sl_atr_mult=sl_m, tp_atr_mult=10.0)
        t0 = time.time()
        r = run_trend_backtest_v2(
            strat, df.copy(), multi_tf_df=multi_tf,
            initial_capital=INITIAL, max_bars_held=168,
            exit_mode='trailing_ema', sl_atr_mult=sl_m,
            trail_ema_period=ema_p, trail_activate_pct=act,
            exit_confirm_bars=confirm,
        )
        r['name'] = f"TF-{desc}"
        all_results.append(r)
        print(f"  [{desc}] {r['trades']:>3}t WR:{r['win_rate']:>5.1f}% "
              f"R:R:{r['reward_risk']:>4.2f} PF:{r['profit_factor']:>5.2f} "
              f"PnL:{r['total_pnl_pct']:>+7.2f}% (${r['total_pnl_usd']:>+7.2f}) "
              f"DD:{r['max_dd']:>5.1f}% Hold:{r['avg_bars']:>5.1f}h "
              f"{r['exit_reasons']} ({time.time()-t0:.1f}s)")

    # ================================================================
    # C组: TrendFollow - Mixed (大止盈 + EMA追踪 + 趋势确认)
    # ================================================================
    print("\n" + "=" * 95)
    print("  C组: TrendFollow - Mixed (大TP + EMA追踪 + 反转确认)")
    print("=" * 95)

    mixed_configs = [
        (3.0, 10.0, 12, 1.5, 2, 'SL3-TP10-EMA12-Act1.5-C2'),
        (3.0, 8.0, 12, 1.5, 2, 'SL3-TP8-EMA12-Act1.5-C2'),
        (4.0, 10.0, 12, 2.0, 2, 'SL4-TP10-EMA12-Act2-C2'),
        (3.0, 10.0, 8, 1.5, 2, 'SL3-TP10-EMA8-Act1.5-C2'),
        (3.0, 12.0, 12, 2.0, 2, 'SL3-TP12-EMA12-Act2-C2'),
        (3.0, 10.0, 12, 1.5, 3, 'SL3-TP10-EMA12-Act1.5-C3'),
        (3.0, 8.0, 8, 1.0, 2, 'SL3-TP8-EMA8-Act1-C2'),
        (4.0, 8.0, 12, 2.0, 2, 'SL4-TP8-EMA12-Act2-C2'),
        (3.0, 10.0, 12, 1.0, 2, 'SL3-TP10-EMA12-Act1-C2'),
        (3.0, 6.0, 8, 1.5, 2, 'SL3-TP6-EMA8-Act1.5-C2'),
    ]

    for sl_m, tp_m, ema_p, act, confirm, desc in mixed_configs:
        strat = TrendFollowStrategy(ema_fast=15, ema_slow=21, adx_threshold=20,
                                     sl_atr_mult=sl_m, tp_atr_mult=tp_m)
        t0 = time.time()
        r = run_trend_backtest_v2(
            strat, df.copy(), multi_tf_df=multi_tf,
            initial_capital=INITIAL, max_bars_held=168,
            exit_mode='mixed', sl_atr_mult=sl_m, tp_atr_mult=tp_m,
            trail_ema_period=ema_p, trail_activate_pct=act,
            exit_confirm_bars=confirm,
        )
        r['name'] = f"TF-{desc}"
        all_results.append(r)
        print(f"  [{desc}] {r['trades']:>3}t WR:{r['win_rate']:>5.1f}% "
              f"R:R:{r['reward_risk']:>4.2f} PF:{r['profit_factor']:>5.2f} "
              f"PnL:{r['total_pnl_pct']:>+7.2f}% (${r['total_pnl_usd']:>+7.2f}) "
              f"DD:{r['max_dd']:>5.1f}% Hold:{r['avg_bars']:>5.1f}h "
              f"{r['exit_reasons']} ({time.time()-t0:.1f}s)")

    # ================================================================
    # D组: Breakout - 固定止盈 (不同TP倍数)
    # ================================================================
    print("\n" + "=" * 95)
    print("  D组: Breakout - 固定止盈 (SL=3ATR, 不同TP)")
    print("=" * 95)

    for sl_m, tp_m, desc in [(3.0, 6.0, 'SL3-TP6'), (3.0, 8.0, 'SL3-TP8'),
                               (3.0, 10.0, 'SL3-TP10'), (4.0, 8.0, 'SL4-TP8'),
                               (4.0, 10.0, 'SL4-TP10')]:
        strat = BreakoutStrategy(dc_period=30, vol_threshold=0.8,
                                  sl_atr_mult=sl_m, tp_atr_mult=tp_m)
        t0 = time.time()
        r = run_trend_backtest_v2(
            strat, df.copy(), multi_tf_df=multi_tf,
            initial_capital=INITIAL, max_bars_held=168,
            exit_mode='fixed_tp', sl_atr_mult=sl_m, tp_atr_mult=tp_m,
        )
        r['name'] = f"BR-{desc}"
        all_results.append(r)
        print(f"  [{desc}] {r['trades']:>3}t WR:{r['win_rate']:>5.1f}% "
              f"R:R:{r['reward_risk']:>4.2f} PF:{r['profit_factor']:>5.2f} "
              f"PnL:{r['total_pnl_pct']:>+7.2f}% (${r['total_pnl_usd']:>+7.2f}) "
              f"DD:{r['max_dd']:>5.1f}% Hold:{r['avg_bars']:>5.1f}h "
              f"{r['exit_reasons']} ({time.time()-t0:.1f}s)")

    # ================================================================
    # E组: Breakout - Mixed
    # ================================================================
    print("\n" + "=" * 95)
    print("  E组: Breakout - Mixed")
    print("=" * 95)

    for sl_m, tp_m, ema_p, act, confirm, desc in [
        (3.0, 10.0, 12, 1.5, 2, 'SL3-TP10-EMA12-Act1.5-C2'),
        (3.0, 8.0, 12, 1.5, 2, 'SL3-TP8-EMA12-Act1.5-C2'),
        (4.0, 10.0, 12, 2.0, 2, 'SL4-TP10-EMA12-Act2-C2'),
    ]:
        strat = BreakoutStrategy(dc_period=30, vol_threshold=0.8,
                                  sl_atr_mult=sl_m, tp_atr_mult=tp_m)
        t0 = time.time()
        r = run_trend_backtest_v2(
            strat, df.copy(), multi_tf_df=multi_tf,
            initial_capital=INITIAL, max_bars_held=168,
            exit_mode='mixed', sl_atr_mult=sl_m, tp_atr_mult=tp_m,
            trail_ema_period=ema_p, trail_activate_pct=act,
            exit_confirm_bars=confirm,
        )
        r['name'] = f"BR-{desc}"
        all_results.append(r)
        print(f"  [{desc}] {r['trades']:>3}t WR:{r['win_rate']:>5.1f}% "
              f"R:R:{r['reward_risk']:>4.2f} PF:{r['profit_factor']:>5.2f} "
              f"PnL:{r['total_pnl_pct']:>+7.2f}% (${r['total_pnl_usd']:>+7.2f}) "
              f"DD:{r['max_dd']:>5.1f}% Hold:{r['avg_bars']:>5.1f}h "
              f"{r['exit_reasons']} ({time.time()-t0:.1f}s)")

    # ================================================================
    # 总排名
    # ================================================================
    print("\n" + "=" * 95)
    print("  总排名 (500U) - 按最终资金排序")
    print("=" * 95)

    # 过滤掉0交易的
    valid = [r for r in all_results if r['trades'] > 0]
    valid.sort(key=lambda r: r['final'], reverse=True)

    print(f"\n{'#':<4} | {'Strategy':<32} | {'Tr':>3} | {'WR':>5} | "
          f"{'R:R':>5} | {'PF':>5} | {'PnL%':>8} | {'PnL$':>9} | "
          f"{'Final':>10} | {'DD':>5} | {'Hold':>5} | Exits")
    print("-" * 140)

    for rank, r in enumerate(valid[:20], 1):
        medal = {1: "🥇", 2: "🥈", 3: "🥉"}.get(rank, f" {rank}")
        exits_str = ' '.join(f"{k}:{v}" for k, v in list(r['exit_reasons'].items())[:3])
        print(f"  {medal:<3} | {r['name']:<32} | {r['trades']:>3} | "
              f"{r['win_rate']:>4.1f}% | {r['reward_risk']:>5.2f} | "
              f"{r['profit_factor']:>5.2f} | {r['total_pnl_pct']:>+7.2f}% | "
              f"${r['total_pnl_usd']:>+8.2f} | ${r['final']:>9.2f} | "
              f"{r['max_dd']:>4.1f}% | {r['avg_bars']:>4.1f}h | {exits_str}")

    # 冠军详情
    if valid:
        best = valid[0]
        print(f"\n{'='*95}")
        print(f"  🏆 冠军: {best['name']}")
        print(f"     初始: ${best['initial']:.0f}  →  最终: ${best['final']:.2f}  "
              f"({best['total_pnl_pct']:+.2f}%, ${best['total_pnl_usd']:+.2f})")
        print(f"     交易: {best['trades']}笔  胜率: {best['win_rate']}%  "
              f"盈亏比: {best['reward_risk']}  PF: {best['profit_factor']}")
        print(f"     最大回撤: {best['max_dd']}%  Sharpe: {best['sharpe']}  "
              f"平均持仓: {best['avg_bars']}h")
        print(f"     出场方式: {best['exit_reasons']}")

        if best['trades_list']:
            print(f"\n  最近15笔交易:")
            print(f"  {'Side':<5} | {'Entry':<16} | {'Entry$':>10} | {'Exit$':>10} | "
                  f"{'PnL%':>7} | {'Bars':>5} | {'Trail':>5} | Exit Reason")
            print(f"  {'-'*100}")
            for t in best['trades_list'][-15:]:
                side = "LONG " if t['side'] == 'long' else "SHORT"
                entry_ts = pd.to_datetime(t['entry_time']).strftime('%m-%d %H:%M')
                pnl_mark = "+" if t['pnl_pct'] > 0 else ""
                trail = "Yes" if t.get('trailing_used') else "No"
                print(f"  {side:<5} | {entry_ts:<16} | {t['entry_price']:>10.1f} | "
                      f"{t['exit_price']:>10.1f} | {pnl_mark}{t['pnl_pct']:>6.2f}% | "
                      f"{t['bars_held']:>5} | {trail:>5} | {t['reason'][:40]}")

        # Top3 盈利最大单笔
        if best['trades_list']:
            top3 = sorted(best['trades_list'], key=lambda t: t['pnl_pct'], reverse=True)[:3]
            print(f"\n  最大盈利TOP3:")
            for t in top3:
                side = "LONG " if t['side'] == 'long' else "SHORT"
                entry_ts = pd.to_datetime(t['entry_time']).strftime('%m-%d %H:%M')
                print(f"    {side} {entry_ts} | {t['entry_price']:.1f} → {t['exit_price']:.1f} | "
                      f"+{t['pnl_pct']:.2f}% | {t['bars_held']}h | {t['reason'][:30]}")

    print(f"\n{'='*95}")
    print(f"  回测完成: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*95}")

    # 保存结果
    import json
    save = []
    for r in valid[:20]:
        save.append({
            'name': r['name'], 'final': r['final'],
            'pnl_pct': r['total_pnl_pct'], 'pnl_usd': r['total_pnl_usd'],
            'trades': r['trades'], 'wr': r['win_rate'],
            'rr': r['reward_risk'], 'pf': r['profit_factor'],
            'dd': r['max_dd'], 'sharpe': r['sharpe'],
            'avg_hold': r['avg_bars'], 'exits': r['exit_reasons'],
        })
    with open('/mnt/c/btcTradeAuto/backtest_trend_500u_v2_results.json', 'w') as f:
        json.dump(save, f, indent=2, ensure_ascii=False)
    print(f"\n  结果已保存到 backtest_trend_500u_v2_results.json")


if __name__ == '__main__':
    main()
