"""
BTC V6 三高策略 - 高胜率 + 高盈亏比 + 低回撤
500U本金，5倍杠杆
核心：严格入场(6重确认) + 宽止损让利润跑 + ATR动态止盈
"""

import os
os.environ['HTTPS_PROXY'] = 'http://127.0.0.1:7890'
os.environ['HTTP_PROXY'] = 'http://127.0.0.1:7890'

import numpy as np
import pandas as pd
import ccxt.async_support as ccxt
import asyncio
from datetime import datetime

async def run():
    exchange = ccxt.binance({
        'enableRateLimit': True,
        'options': {'defaultType': 'future'},
        'aiohttp_proxy': 'http://127.0.0.1:7890',
    })

    print("下载BTC/USDT 15m K线...")
    since = exchange.parse8601('2025-01-01T00:00:00Z')
    all_ohlcv = []
    while True:
        ohlcv = await exchange.fetch_ohlcv('BTC/USDT', '15m', since=since, limit=1000)
        if not ohlcv:
            break
        all_ohlcv.extend(ohlcv)
        since = ohlcv[-1][0] + 1
        if since > exchange.milliseconds():
            break
        await asyncio.sleep(0.5)

    df = pd.DataFrame(all_ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    print(f"共 {len(df)} 根K线")

    # ===== 指标计算 =====
    # EMA
    df['ema9'] = df['close'].ewm(span=9).mean()
    df['ema21'] = df['close'].ewm(span=21).mean()
    df['ema50'] = df['close'].ewm(span=50).mean()
    df['ema200'] = df['close'].ewm(span=200).mean()

    # RSI
    for period in [6, 14]:
        delta = df['close'].diff()
        gain = delta.where(delta > 0, 0).rolling(period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
        rs = gain / loss
        df[f'rsi{period}'] = 100 - (100 / (1 + rs))

    # MACD 12/26/9
    ema12 = df['close'].ewm(span=12).mean()
    ema26 = df['close'].ewm(span=26).mean()
    df['macd'] = ema12 - ema26
    df['macd_signal'] = df['macd'].ewm(span=9).mean()
    df['macd_hist'] = df['macd'] - df['macd_signal']

    # ATR
    high_low = df['high'] - df['low']
    high_close = (df['high'] - df['close'].shift()).abs()
    low_close = (df['low'] - df['close'].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df['atr14'] = tr.rolling(14).mean()

    # ADX + DI
    plus_dm = df['high'].diff()
    minus_dm = -df['low'].diff()
    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)
    atr14 = tr.rolling(14).mean()
    df['plus_di'] = 100 * (plus_dm.rolling(14).mean() / atr14)
    df['minus_di'] = 100 * (minus_dm.rolling(14).mean() / atr14)
    dx = 100 * abs(df['plus_di'] - df['minus_di']) / (df['plus_di'] + df['minus_di'])
    df['adx'] = dx.rolling(14).mean()

    # 成交量
    df['vol_ema'] = df['volume'].ewm(span=20).mean()
    df['vol_ratio'] = df['volume'] / df['vol_ema']

    # 布林带
    df['bb_mid'] = df['close'].rolling(20).mean()
    bb_std = df['close'].rolling(20).std()
    df['bb_upper'] = df['bb_mid'] + 2 * bb_std
    df['bb_lower'] = df['bb_mid'] - 2 * bb_std
    df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_mid'] * 100

    # EMA斜率
    df['ema9_slope'] = (df['ema9'] - df['ema9'].shift(5)) / df['ema9'].shift(5) * 100
    df['ema21_slope'] = (df['ema21'] - df['ema21'].shift(5)) / df['ema21'].shift(5) * 100

    # ===== 回测 =====
    LEVERAGE = 5
    FEE = 0.0004  # 0.04%
    balance = 500
    peak_balance = balance
    max_dd = 0
    position = None
    trades = []
    consec_wins = 0
    consec_losses = 0
    max_consec_wins = 0
    max_consec_losses = 0

    # 入场冷却：出场后等N根K线再入场
    cooldown = 0

    df = df.dropna().reset_index(drop=True)

    for i in range(210, len(df)):
        row = df.iloc[i]
        prev = df.iloc[i-1]
        price = row['close']

        if cooldown > 0:
            cooldown -= 1

        # === 持仓管理 ===
        if position:
            entry = position['entry']
            side = position['side']
            unrealized = ((price - entry) / entry * LEVERAGE) if side == 'long' else ((entry - price) / entry * LEVERAGE)
            position['max_pnl'] = max(position['max_pnl'], unrealized)
            position['bars'] += 1

            atr = row['atr14']

            # 1. 硬止损：入场价 ± 1.5倍ATR
            if atr and atr > 0:
                sl_dist = (atr * 1.5) / entry
                if side == 'long' and ((entry - price) / entry) >= sl_dist:
                    net = unrealized - FEE * 2
                    balance *= (1 + net)
                    trades.append({**position, 'exit_price': price, 'exit_time': row['timestamp'], 'pnl': net, 'reason': 'atr_stop'})
                    position = None
                    cooldown = 2
                    continue
                elif side == 'short' and ((price - entry) / entry) >= sl_dist:
                    net = unrealized - FEE * 2
                    balance *= (1 + net)
                    trades.append({**position, 'exit_price': price, 'exit_time': row['timestamp'], 'pnl': net, 'reason': 'atr_stop'})
                    position = None
                    cooldown = 2
                    continue

            # 2. 移动止损：盈利超过2倍ATR后，用2倍ATR追踪
            if atr and atr > 0 and unrealized > 0:
                profit_atr = unrealized / (sl_dist * LEVERAGE) if sl_dist > 0 else 0
                if profit_atr >= 2:
                    trail = (atr * 2.0) / entry * LEVERAGE
                    if unrealized < position['max_pnl'] - trail:
                        net = unrealized - FEE * 2
                        balance *= (1 + net)
                        trades.append({**position, 'exit_price': price, 'exit_time': row['timestamp'], 'pnl': net, 'reason': 'trailing'})
                        position = None
                        cooldown = 2
                        continue

            # 3. 趋势反转退出
            if side == 'long':
                trend_break = (
                    row['macd'] < row['macd_signal'] and
                    prev['macd'] < prev['macd_signal'] and
                    row['ema9'] < row['ema21']
                )
                overbought = row['rsi6'] > 80
                if trend_break or overbought:
                    net = unrealized - FEE * 2
                    balance *= (1 + net)
                    trades.append({**position, 'exit_price': price, 'exit_time': row['timestamp'], 'pnl': net, 'reason': 'trend_break' if trend_break else 'overbought'})
                    position = None
                    cooldown = 2
                    continue
            else:
                trend_break = (
                    row['macd'] > row['macd_signal'] and
                    prev['macd'] > prev['macd_signal'] and
                    row['ema9'] > row['ema21']
                )
                oversold = row['rsi6'] < 20
                if trend_break or oversold:
                    net = unrealized - FEE * 2
                    balance *= (1 + net)
                    trades.append({**position, 'exit_price': price, 'exit_time': row['timestamp'], 'pnl': net, 'reason': 'trend_break' if trend_break else 'oversold'})
                    position = None
                    cooldown = 2
                    continue

            # 4. 超时退出：持仓超过80根K线(20小时)
            if position['bars'] >= 80:
                net = unrealized - FEE * 2
                balance *= (1 + net)
                trades.append({**position, 'exit_price': price, 'exit_time': row['timestamp'], 'pnl': net, 'reason': 'timeout'})
                position = None
                cooldown = 2
                continue

        # === 开仓 ===
        if position is None and cooldown == 0:
            # 6重确认做多：
            # 1. ADX > 25（强趋势）
            # 2. +DI > -DI（多头主导）
            # 3. EMA9 > EMA21 > EMA50（三线多头）
            # 4. MACD金叉且hist > 0
            # 5. RSI14在40-65之间（有上涨空间）
            # 6. 成交量放大 + 阳线
            long_signal = (
                row['adx'] > 25 and
                row['plus_di'] > row['minus_di'] and
                row['ema9'] > row['ema21'] > row['ema50'] and
                row['macd'] > row['macd_signal'] and row['macd_hist'] > 0 and
                40 < row['rsi14'] < 65 and
                row['vol_ratio'] > 0.8 and
                price > prev['open'] and  # 阳线
                row['ema9_slope'] > 0  # 动量向上
            )

            short_signal = (
                row['adx'] > 25 and
                row['minus_di'] > row['plus_di'] and
                row['ema9'] < row['ema21'] < row['ema50'] and
                row['macd'] < row['macd_signal'] and row['macd_hist'] < 0 and
                35 < row['rsi14'] < 60 and
                row['vol_ratio'] > 0.8 and
                price < prev['open'] and  # 阴线
                row['ema9_slope'] < 0  # 动量向下
            )

            if long_signal:
                position = {'side': 'long', 'entry': price, 'entry_time': row['timestamp'], 'max_pnl': 0, 'bars': 0}
            elif short_signal:
                position = {'side': 'short', 'entry': price, 'entry_time': row['timestamp'], 'max_pnl': 0, 'bars': 0}

    # 平仓
    if position:
        last = df.iloc[-1]
        side = position['side']
        pnl = ((last['close'] - position['entry']) / position['entry'] * LEVERAGE) if side == 'long' else ((position['entry'] - last['close']) / position['entry'] * LEVERAGE)
        net = pnl - FEE * 2
        balance *= (1 + net)
        trades.append({**position, 'exit_price': last['close'], 'exit_time': last['timestamp'], 'pnl': net, 'reason': 'end'})

    # ===== 统计 =====
    wins = [t for t in trades if t['pnl'] > 0]
    losses = [t for t in trades if t['pnl'] <= 0]

    total_profit = sum(t['pnl'] for t in wins) if wins else 0
    total_loss = sum(abs(t['pnl']) for t in losses) if losses else 0

    # 连胜连亏
    for t in trades:
        if t['pnl'] > 0:
            consec_wins += 1
            consec_losses = 0
            max_consec_wins = max(max_consec_wins, consec_wins)
        else:
            consec_losses += 1
            consec_wins = 0
            max_consec_losses = max(max_consec_losses, consec_losses)

    # 最大回撤
    bal = 500
    peak = 500
    max_dd = 0
    for t in trades:
        bal *= (1 + t['pnl'])
        peak = max(peak, bal)
        dd = (peak - bal) / peak
        max_dd = max(max_dd, dd)

    print(f"\n{'='*60}")
    print(f"  BTC V6 三高策略 回测报告")
    print(f"{'='*60}")
    print(f"  本金: 500 USDT | 杠杆: 5x | 时间: 2025-01 ~ 2026-04")
    print(f"{'='*60}")
    print(f"  最终资金:     {balance:>12.2f} USDT")
    print(f"  总收益:       {(balance/500-1)*100:>+12.2f}%")
    print(f"  总交易:       {len(trades):>12} 笔")
    print(f"  盈利/亏损:    {len(wins)}/{len(losses)} 笔")
    print(f"  胜率:         {len(wins)/len(trades)*100:>11.1f}%" if trades else "")
    print(f"  盈亏比:       {total_profit/total_loss:>12.2f}" if total_loss > 0 else "")
    print(f"  平均盈利:     {np.mean([t['pnl'] for t in wins])*100 if wins else 0:>+11.2f}%")
    print(f"  平均亏损:     {np.mean([t['pnl'] for t in losses])*100 if losses else 0:>+11.2f}%")
    print(f"  最大单笔盈利: {max(t['pnl'] for t in trades)*100 if trades else 0:>+11.2f}%")
    print(f"  最大单笔亏损: {min(t['pnl'] for t in trades)*100 if trades else 0:>+11.2f}%")
    print(f"  最大回撤:     {max_dd*100:>11.2f}%")
    print(f"  最大连胜/连亏: {max_consec_wins}/{max_consec_losses}")
    print(f"{'='*60}")

    # 退出原因
    reasons = {}
    for t in trades:
        r = t['reason']
        reasons[r] = reasons.get(r, 0) + 1
    print(f"  退出原因:")
    for r, c in sorted(reasons.items(), key=lambda x: -x[1]):
        print(f"    {r}: {c}")

    # 月度
    print(f"\n  月度收益:")
    monthly = {}
    b = 500
    for t in trades:
        m = t['exit_time'].strftime('%Y-%m')
        if m not in monthly:
            monthly[m] = b
        monthly[m] *= (1 + t['pnl'])
        b = monthly[m]
    for m, v in sorted(monthly.items()):
        prev_m = sorted(monthly.items())[sorted(monthly.keys()).index(m)-1][1] if sorted(monthly.keys()).index(m) > 0 else 500
        pct = (v/prev_m - 1)*100
        print(f"    {m}: {pct:>+7.2f}% (余额: {v:.0f}U)")

    print(f"\n  500U复利 -> {balance:.2f}U")

    # 10000U目标测算
    if balance > 500:
        monthly_rate = (balance/500) ** (1/16) - 1  # 16个月
        months_to_10k = np.log(10000/500) / np.log(1 + monthly_rate) if monthly_rate > 0 else float('inf')
        print(f"  按此月收益率，500U -> 10000U 约 {months_to_10k:.0f} 个月")

    await exchange.close()

asyncio.run(run())
