# -*- coding: utf-8 -*-
"""
MomentumRide 策略 - 动量骑乘策略

核心思路:
- 用多指标共振确认趋势启动（EMA+MACD+RSI+成交量）
- 宽止损（3x ATR）给足空间
- 跟踪止盈：利润超过1.5x止损后，止损移到成本线；利润超过2.5x后，止损移到1x利润位
- 不需要4h时间框架一致（去掉这个强约束，允许更多交易机会）
- 目标: 少交易(50-100次/半年)，每次吃大波段(2-5%)
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import time, logging, numpy as np, pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'backtest_momentum_result.txt')
F = open(OUT, 'w', encoding='utf-8')
def p(msg=''):
    print(msg); F.write(msg + '\n'); F.flush()

logging.basicConfig(level=logging.WARNING)

INITIAL = 500.0
DAYS = 180

p("=== MomentumRide 500U Backtest ===")
p(f"Loading data ({DAYS}d)...")
from backtest import load_data, load_multi_tf_data
df = load_data(DAYS)
p(f"  {len(df)} bars  {df['timestamp'].iloc[0]} ~ {df['timestamp'].iloc[-1]}")
multi = load_multi_tf_data(DAYS + 10)

from backtest import BacktestResult
from filters import VolatilityFilter, VolumeFilter, FilterPipeline

class MomentumRideStrategy:
    name = "MomentumRide"

    def __init__(self, ema_fast=10, ema_slow=30, macd_fast=8, macd_slow=21, macd_signal=5,
                 rsi_period=12, rsi_filter_lo=35, rsi_filter_hi=65,
                 atr_period=14, sl_atr_mult=3.0, trail_start_mult=1.5, trail_lock_mult=1.0,
                 vol_period=20, vol_mult=1.0,
                 max_bars=120, require_macd_cross=False):
        self.ema_fast = ema_fast
        self.ema_slow = ema_slow
        self.macd_fast = macd_fast
        self.macd_slow = macd_slow
        self.macd_signal = macd_signal
        self.rsi_period = rsi_period
        self.rsi_filter_lo = rsi_filter_lo
        self.rsi_filter_hi = rsi_filter_hi
        self.atr_period = atr_period
        self.sl_atr_mult = sl_atr_mult
        self.trail_start_mult = trail_start_mult
        self.trail_lock_mult = trail_lock_mult
        self.vol_period = vol_period
        self.vol_mult = vol_mult
        self.max_bars = max_bars
        self.require_macd_cross = require_macd_cross

    def calculate_indicators(self, df):
        close = df['close']
        high, low, volume = df['high'], df['low'], df['volume']

        # EMA
        df['ema_f'] = close.ewm(span=self.ema_fast, adjust=False).mean()
        df['ema_s'] = close.ewm(span=self.ema_slow, adjust=False).mean()

        # MACD
        ema_mf = close.ewm(span=self.macd_fast, adjust=False).mean()
        ema_ms = close.ewm(span=self.macd_slow, adjust=False).mean()
        df['macd'] = ema_mf - ema_ms
        df['macd_sig'] = df['macd'].ewm(span=self.macd_signal, adjust=False).mean()
        df['macd_hist'] = df['macd'] - df['macd_sig']

        # MACD交叉
        df['macd_cross_up'] = (df['macd'].shift(1) <= df['macd_sig'].shift(1)) & (df['macd'] > df['macd_sig'])
        df['macd_cross_down'] = (df['macd'].shift(1) >= df['macd_sig'].shift(1)) & (df['macd'] < df['macd_sig'])

        # RSI
        delta = close.diff()
        gain = delta.where(delta > 0, 0.0)
        loss = (-delta).where(delta < 0, 0.0)
        avg_gain = gain.rolling(self.rsi_period).mean()
        avg_loss = loss.rolling(self.rsi_period).mean()
        rs = avg_gain / avg_loss.replace(0, 1e-10)
        df['rsi'] = 100 - (100 / (1 + rs))

        # ATR
        tr = pd.concat([
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ], axis=1).max(axis=1)
        df['atr'] = tr.rolling(self.atr_period).mean()

        # 成交量
        df['vol_ma'] = volume.rolling(self.vol_period).mean()

        # EMA交叉
        df['ema_cross_up'] = (df['ema_f'].shift(1) <= df['ema_s'].shift(1)) & (df['ema_f'] > df['ema_s'])
        df['ema_cross_down'] = (df['ema_f'].shift(1) >= df['ema_s'].shift(1)) & (df['ema_f'] < df['ema_s'])

        # EMA趋势
        df['ema_bull'] = df['ema_f'] > df['ema_s']
        df['ema_bear'] = df['ema_f'] < df['ema_s']

        return df

    def generate_entry_signal(self, df, multi_tf=None):
        curr = df.iloc[-1]
        atr = curr.get('atr', 0)
        if atr <= 0:
            return {'signal': 'none'}

        rsi = curr.get('rsi', 50)
        macd_hist = curr.get('macd_hist', 0)

        # 成交量过滤（宽松）
        vol_ma = curr.get('vol_ma', 0)
        if vol_ma > 0:
            vol_ratio = curr['volume'] / vol_ma
            if vol_ratio < self.vol_mult:
                return {'signal': 'none'}

        # ====== 做多条件 ======
        # 核心: EMA金叉 或 MACD金叉（至少一个方向信号）
        ema_long = curr.get('ema_cross_up', False)
        macd_long = curr.get('macd_cross_up', False)

        # 辅助确认: MACD柱为正, RSI不在超买区
        confirm_long = macd_hist > 0 and rsi < self.rsi_filter_hi

        if (ema_long or macd_long or (self.require_macd_cross and macd_long)) and confirm_long:
            # 额外: EMA趋势多头 或 刚金叉
            if curr.get('ema_bull', False) or ema_long:
                return {
                    'signal': 'long',
                    'stoploss': round(curr['close'] - self.sl_atr_mult * atr, 2),
                    'takeprofit': round(curr['close'] + self.sl_atr_mult * atr * 4, 2),  # 4x止损 = 12x ATR目标
                    'reason': f'{"EMA金叉" if ema_long else "MACD金叉"} RSI:{rsi:.0f} H:{macd_hist:.0f}',
                    'atr': atr,
                }

        # ====== 做空条件 ======
        ema_short = curr.get('ema_cross_down', False)
        macd_short = curr.get('macd_cross_down', False)
        confirm_short = macd_hist < 0 and rsi > self.rsi_filter_lo

        if (ema_short or macd_short) and confirm_short:
            if curr.get('ema_bear', False) or ema_short:
                return {
                    'signal': 'short',
                    'stoploss': round(curr['close'] + self.sl_atr_mult * atr, 2),
                    'takeprofit': round(curr['close'] - self.sl_atr_mult * atr * 4, 2),
                    'reason': f'{"EMA死叉" if ema_short else "MACD死叉"} RSI:{rsi:.0f} H:{macd_hist:.0f}',
                    'atr': atr,
                }

        return {'signal': 'none'}

    def generate_exit_signal(self, df, position_info):
        curr = df.iloc[-1]
        side = position_info['side']
        macd_hist = curr.get('macd_hist', 0)

        # MACD柱反转 → 出场
        if side == 'long' and macd_hist < 0:
            return {'should_exit': True, 'reason': 'MACD柱转负'}
        if side == 'short' and macd_hist > 0:
            return {'should_exit': True, 'reason': 'MACD柱转正'}

        # EMA反向交叉 → 出场
        if side == 'long' and curr.get('ema_cross_down', False):
            return {'should_exit': True, 'reason': 'EMA死叉'}
        if side == 'short' and curr.get('ema_cross_up', False):
            return {'should_exit': True, 'reason': 'EMA金叉'}

        return {'should_exit': False}


def run_backtest_trailing(strategy, df, multi_tf_df=None, initial_capital=500.0,
                          fee_pct=0.001, start_skip=80, max_bars_held=120):
    """带跟踪止损的回测引擎"""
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
    entry_atr = 0.0
    sl_distance = 0.0
    trail_activated = False
    peak_profit = 0.0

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
                stoploss = signal.get('stoploss')
                takeprofit = signal.get('takeprofit')
                entry_reason = signal.get('reason', '')
                entry_atr = signal.get('atr', 0)
                sl_distance = abs(price - stoploss) if stoploss else 0
                trail_activated = False
                peak_profit = 0.0
        else:
            closed = False
            close_reason = ''
            close_price = price

            # 计算当前浮动盈亏
            if position_side == 'long':
                unrealized = (high - entry_price) / entry_price  # 用high判断跟踪触发
                unrealized_close = (price - entry_price) / entry_price
            else:
                unrealized = (entry_price - low) / entry_price
                unrealized_close = (entry_price - price) / entry_price

            peak_profit = max(peak_profit, unrealized)

            # ====== 跟踪止损逻辑 ======
            if sl_distance > 0:
                profit_mult = unrealized / (sl_distance / entry_price) if sl_distance > 0 else 0

                # 激活跟踪: 利润超过trail_start_mult倍止损距离
                if not trail_activated and profit_mult >= strategy.trail_start_mult:
                    trail_activated = True

                if trail_activated:
                    # 跟踪止损: 锁定trail_lock_mult倍的止损距离利润
                    locked_profit = strategy.trail_lock_mult * sl_distance / entry_price
                    new_stop_price = entry_price * (1 + locked_profit) if position_side == 'long' else entry_price * (1 - locked_profit)

                    # 止损只能往有利方向移动
                    if position_side == 'long':
                        if new_stop_price > stoploss:
                            stoploss = new_stop_price
                    else:
                        if new_stop_price < stoploss:
                            stoploss = new_stop_price

            # ====== 止损/止盈检测 ======
            if position_side == 'long':
                if stoploss is not None and low <= stoploss:
                    close_price = stoploss
                    close_reason = 'TrailingSL' if trail_activated else 'SL'
                    closed = True
                elif takeprofit is not None and high >= takeprofit:
                    close_price = takeprofit
                    close_reason = 'TP'
                    closed = True
            elif position_side == 'short':
                if stoploss is not None and high >= stoploss:
                    close_price = stoploss
                    close_reason = 'TrailingSL' if trail_activated else 'SL'
                    closed = True
                elif takeprofit is not None and low <= takeprofit:
                    close_price = takeprofit
                    close_reason = 'TP'
                    closed = True

            # ====== 策略出场 ======
            if not closed:
                pos_info = {
                    'side': position_side,
                    'entry_price': entry_price,
                    'entry_time': str(df.iloc[entry_idx]['timestamp']),
                }
                exit_sig = strategy.generate_exit_signal(df_slice, pos_info)
                if exit_sig.get('should_exit', False):
                    close_price = price
                    close_reason = exit_sig.get('reason', 'exit')
                    closed = True

            bars_held = i - entry_idx
            if not closed and bars_held >= max_bars_held:
                close_price = price
                close_reason = f'Timeout'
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
                    'trailed': trail_activated,
                })

                in_position = False
                position_side = None
                stoploss = None
                takeprofit = None

        result.equity_curve.append(capital)

    return result


# =============================================
# PHASE 1: 参数扫描
# =============================================
p(f"\n{'='*70}")
p("  PHASE 1: MomentumRide Parameter Scan")
p(f"{'='*70}")

param_sets = [
    {'sl_atr_mult': 2.5, 'trail_start_mult': 1.2, 'trail_lock_mult': 0.5, 'name': 'v1-TightTrail'},
    {'sl_atr_mult': 3.0, 'trail_start_mult': 1.5, 'trail_lock_mult': 0.8, 'name': 'v2-Balanced'},
    {'sl_atr_mult': 3.0, 'trail_start_mult': 1.5, 'trail_lock_mult': 1.0, 'name': 'v3-WideTrail'},
    {'sl_atr_mult': 3.5, 'trail_start_mult': 1.5, 'trail_lock_mult': 1.0, 'name': 'v4-WideSL'},
    {'sl_atr_mult': 2.0, 'trail_start_mult': 1.0, 'trail_lock_mult': 0.5, 'name': 'v5-Aggressive'},
    {'sl_atr_mult': 4.0, 'trail_start_mult': 2.0, 'trail_lock_mult': 1.5, 'name': 'v6-Loose'},
    {'sl_atr_mult': 3.0, 'trail_start_mult': 1.0, 'trail_lock_mult': 0.5, 'ema_fast': 8, 'ema_slow': 21, 'name': 'v7-FastEMA'},
    {'sl_atr_mult': 3.0, 'trail_start_mult': 1.5, 'trail_lock_mult': 1.0, 'require_macd_cross': True, 'name': 'v8-MACDReq'},
]

scan_results = []
for params in param_sets:
    name = params.pop('name')
    t0 = time.time()
    strat = MomentumRideStrategy(**params)
    try:
        r = run_backtest_trailing(strat, df.copy(), multi_tf_df=multi,
                                  initial_capital=INITIAL, max_bars_held=strat.max_bars)
        scan_results.append((name, r, params))
        pf = f"{r.profit_factor:.2f}" if r.profit_factor != float('inf') else "INF"
        trailed = sum(1 for t in r.trades if t.get('trailed'))
        p(f"  {name:20s} {r.total_trades:3d}T WR:{r.win_rate:4.0f}% "
          f"PnL:{r.total_pnl_pct:+6.1f}% ${r.final_capital:7.2f} "
          f"DD:{r.max_drawdown_pct:5.1f}% PF:{pf} "
          f"AvgW:{r.avg_win_pct:+.2f}% AvgL:{r.avg_loss_pct:+.2f}% "
          f"L/S:{r.long_trades}/{r.short_trades} Trail:{trailed} ({time.time()-t0:.0f}s)")
    except Exception as e:
        p(f"  {name:20s} ERROR: {e}")
        import traceback; traceback.print_exc()

scan_results.sort(key=lambda x: x[1].final_capital, reverse=True)
best_name, best_r, best_params = scan_results[0]
p(f"\n  Best: {best_name} -> ${best_r.final_capital:.2f} ({best_r.total_pnl_pct:+.2f}%)")

# =============================================
# PHASE 2: 最佳配置 + 过滤器组合
# =============================================
p(f"\n{'='*70}")
p("  PHASE 2: Best Config + Filter Combos")
p(f"{'='*70}")

from filters import SessionFilter, TrendAlignmentFilter

filter_combos = [
    ('No Filter', FilterPipeline([])),
    ('Vol+Vol', FilterPipeline([
        VolatilityFilter(atr_period=14, lookback=100, low_pct=10, high_pct=95),
        VolumeFilter(period=20, threshold=0.6),
    ])),
    ('Vol+Vol+Session', FilterPipeline([
        VolatilityFilter(atr_period=14, lookback=100, low_pct=10, high_pct=95),
        VolumeFilter(period=20, threshold=0.6),
        SessionFilter(sessions=['eu', 'us']),
    ])),
    ('Light(All)', FilterPipeline([
        VolatilityFilter(atr_period=14, lookback=100, low_pct=15, high_pct=92),
        VolumeFilter(period=20, threshold=0.8),
    ])),
]

filter_results = []
for name, pipeline in filter_combos:
    for sname, sr, sparams in scan_results[:3]:  # Top 3
        t0 = time.time()
        strat = MomentumRideStrategy(**sparams)
        try:
            r = run_backtest_trailing(strat, df.copy(), multi_tf_df=multi,
                                      initial_capital=INITIAL,
                                      filter_pipeline=pipeline if name != 'No Filter' else None,
                                      max_bars_held=strat.max_bars)
            label = f"{sname}+{name}"
            filter_results.append((label, r))
            pf = f"{r.profit_factor:.2f}" if r.profit_factor != float('inf') else "INF"
            blk = r._filters_blocked if hasattr(r, '_filters_blocked') else 0
            p(f"  {label:35s} {r.total_trades:3d}T WR:{r.win_rate:4.0f}% "
              f"PnL:{r.total_pnl_pct:+6.1f}% ${r.final_capital:7.2f} "
              f"DD:{r.max_drawdown_pct:5.1f}% PF:{pf} Blk:{blk} ({time.time()-t0:.0f}s)")
        except Exception as e:
            p(f"  {sname}+{name:25s} ERROR: {e}")

# =============================================
# PHASE 3: 与旧策略对比
# =============================================
p(f"\n{'='*70}")
p("  PHASE 3: vs Old Strategies")
p(f"{'='*70}")

from strategies.trend_follow import TrendFollowStrategy
from strategies.breakout import BreakoutStrategy

old_strats = [
    TrendFollowStrategy(ema_fast=15, ema_slow=21, adx_threshold=20, sl_atr_mult=2.0, tp_atr_mult=4.0),
    BreakoutStrategy(dc_period=30, vol_threshold=0.8, sl_atr_mult=1.5, tp_atr_mult=3.0),
]

from backtest import run_backtest
for strat in old_strats:
    t0 = time.time()
    r = run_backtest(strat, df.copy(), multi_tf_df=multi, initial_capital=INITIAL)
    pf = f"{r.profit_factor:.2f}" if r.profit_factor != float('inf') else "INF"
    p(f"  {strat.name:20s} {r.total_trades:3d}T WR:{r.win_rate:4.0f}% "
      f"PnL:{r.total_pnl_pct:+6.1f}% ${r.final_capital:7.2f} "
      f"DD:{r.max_drawdown_pct:5.1f}% PF:{pf} ({time.time()-t0:.0f}s)")

# =============================================
# FINAL RANKING
# =============================================
p(f"\n{'='*70}")
p(f"  FINAL RANKING (Initial: ${INITIAL})")
p(f"{'='*70}")

all_r = [(name, r) for name, r, _ in scan_results] + filter_results
all_r.sort(key=lambda x: x[1].final_capital, reverse=True)

p(f"\n{'#':^4}| {'Config':^35} | {'Trades':^6} | {'Win%':^6} | {'AvgW%':^6} | {'AvgL%':^6} | "
  f"{'PF':^5} | {'PnL%':^7} | {'Final':^10} | {'DD':^6} | {'Sharpe':^6}")
p("-" * 120)

for rank, (name, r) in enumerate(all_r, 1):
    medal = {1: "[1st]", 2: "[2nd]", 3: "[3rd]"}.get(rank, f" [{rank}]")
    pf = f"{r.profit_factor:.2f}" if r.profit_factor != float('inf') else " INF"
    p(f"{medal:^5}| {name:^35} | {r.total_trades:^6} | "
      f"{r.win_rate:^5.1f}% | {r.avg_win_pct:^+5.2f}% | {r.avg_loss_pct:^+5.2f}% | "
      f"{pf:^5} | {r.total_pnl_pct:^+6.2f}% | ${r.final_capital:^9.2f} | "
      f"{r.max_drawdown_pct:^5.1f}% | {r.sharpe_ratio:^5.2f}")

p("-" * 120)

# Top 3 详细日志
for rank in range(min(3, len(all_r))):
    name, r = all_r[rank]
    medal = {0: "[1st]", 1: "[2nd]", 2: "[3rd]"}.get(rank, f"[{rank+1}]")
    trailed = sum(1 for t in r.trades if t.get('trailed'))
    p(f"\n{medal} {name}")
    p(f"   ${INITIAL:.2f} -> ${r.final_capital:.2f} (PnL: ${r.total_pnl_usd:+.2f}, {r.total_pnl_pct:+.2f}%)")
    p(f"   WR:{r.win_rate:.1f}%  PF:{r.profit_factor:.2f}  Sharpe:{r.sharpe_ratio:.2f}  DD:{r.max_drawdown_pct:.2f}%")
    p(f"   Long:{r.long_trades}  Short:{r.short_trades}  AvgHold:{r.avg_holding_bars:.1f}h  Trailed:{trailed}")

    # 出场原因统计
    exits = {}
    for t in r.trades:
        k = t['reason'].split('|')[0].strip()
        exits[k] = exits.get(k, 0) + 1
    p(f"   Exits: {exits}")

    if r.trades:
        p(f"   Last 20 trades:")
        p(f"   {'Side':^5}| {'Entry':^14}| {'Entry$':^9}| {'Exit$':^9}| {'PnL%':^7}| {'Bars':^4}| {'Trail':^5}| Reason")
        for t in r.trades[-20:]:
            side = "LONG" if t['side'] == 'long' else "SHORT"
            entry_ts = pd.to_datetime(t['entry_time']).strftime('%m-%d %H:%M')
            pnl_mark = "+" if t['pnl_pct'] > 0 else ""
            trail = "Y" if t.get('trailed') else "N"
            p(f"   {side:^5}| {entry_ts:^14}| {t['entry_price']:^9.1f}| "
              f"{t['exit_price']:^9.1f}| {pnl_mark}{t['pnl_pct']:^6.2f}%| "
              f"{t['bars_held']:^4}| {trail:^5}| {t['reason'][:30]}")

profitable = sum(1 for _, r in all_r if r.total_pnl_usd > 0)
p(f"\n{'='*70}")
p(f"  SUMMARY: {profitable}/{len(all_r)} configs profitable")
if all_r:
    p(f"  Best: ${all_r[0][1].final_capital:.2f} ({all_r[0][1].total_pnl_pct:+.2f}%) - {all_r[0][0]}")
    if len(all_r) > 1:
        p(f"  2nd:  ${all_r[1][1].final_capital:.2f} ({all_r[1][1].total_pnl_pct:+.2f}%) - {all_r[1][0]}")
p(f"{'='*70}")

F.close()
p(f"\nResult saved to {OUT}")
