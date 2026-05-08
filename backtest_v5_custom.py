"""
纯Python回测 V5激进策略 - 不依赖网络
"""
import json
import os
from datetime import datetime

os.environ['HTTPS_PROXY'] = 'http://127.0.0.1:7890'
os.environ['HTTP_PROXY'] = 'http://127.0.0.1:7890'

import numpy as np
import pandas as pd
import ccxt.async_support as ccxt
import asyncio

async def run():
    exchange = ccxt.binance({
        'enableRateLimit': True,
        'options': {'defaultType': 'future'},
        'aiohttp_proxy': 'http://127.0.0.1:7890',
    })

    # 下载15分钟K线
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

    # 计算指标
    df['ema5'] = df['close'].ewm(span=5).mean()
    df['ema13'] = df['close'].ewm(span=13).mean()
    df['ema34'] = df['close'].ewm(span=34).mean()

    # RSI 7
    delta = df['close'].diff()
    gain = delta.where(delta > 0, 0).rolling(7).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(7).mean()
    rs = gain / loss
    df['rsi'] = 100 - (100 / (1 + rs))

    # MACD 6/19/5
    ema6 = df['close'].ewm(span=6).mean()
    ema19 = df['close'].ewm(span=19).mean()
    df['macd'] = ema6 - ema19
    df['macd_signal'] = df['macd'].ewm(span=5).mean()
    df['macd_hist'] = df['macd'] - df['macd_signal']

    # ATR 10
    high_low = df['high'] - df['low']
    high_close = (df['high'] - df['close'].shift()).abs()
    low_close = (df['low'] - df['close'].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df['atr'] = tr.rolling(10).mean()

    # ADX 10
    plus_dm = df['high'].diff()
    minus_dm = -df['low'].diff()
    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)
    atr14 = tr.rolling(10).mean()
    plus_di = 100 * (plus_dm.rolling(10).mean() / atr14)
    minus_di = 100 * (minus_dm.rolling(10).mean() / atr14)
    dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
    df['adx'] = dx.rolling(10).mean()
    df['plus_di'] = plus_di
    df['minus_di'] = minus_di

    # Volume EMA
    df['volume_ema'] = df['volume'].ewm(span=20).mean()

    # BB
    df['bb_middle'] = df['close'].rolling(20).mean()
    bb_std = df['close'].rolling(20).std()
    df['bb_upper'] = df['bb_middle'] + 2 * bb_std
    df['bb_lower'] = df['bb_middle'] - 2 * bb_std

    df['ema_f_slope'] = (df['ema5'] - df['ema5'].shift(3)) / df['ema5'].shift(3) * 100

    # 回测
    leverage = 10
    initial_balance = 100
    balance = initial_balance
    fee = 0.0005  # 0.05% maker
    trades = []
    position = None  # {side, entry_price, entry_time, size, max_profit}

    df = df.dropna().reset_index(drop=True)

    for i in range(60, len(df)):
        row = df.iloc[i]
        price = row['close']

        # 检查持仓
        if position:
            entry = position['entry_price']
            side = position['side']
            pnl_pct = ((price - entry) / entry) * leverage if side == 'long' else ((entry - price) / entry) * leverage
            position['max_profit'] = max(position['max_profit'], pnl_pct)

            # 止损 -3.5%
            if pnl_pct <= -0.035:
                net = pnl_pct - fee * 2
                balance *= (1 + net)
                trades.append({**position, 'exit_price': price, 'exit_time': row['timestamp'], 'pnl': net, 'reason': 'stoploss'})
                position = None
                continue

            # 移动止损：盈利1%后，回撤0.8%退出
            if pnl_pct >= 0.01:
                trailing_stop = position['max_profit'] - 0.008
                if pnl_pct < trailing_stop:
                    net = pnl_pct - fee * 2
                    balance *= (1 + net)
                    trades.append({**position, 'exit_price': price, 'exit_time': row['timestamp'], 'pnl': net, 'reason': 'trailing_stop'})
                    position = None
                    continue

            # 止盈 8%
            if pnl_pct >= 0.08:
                net = pnl_pct - fee * 2
                balance *= (1 + net)
                trades.append({**position, 'exit_price': price, 'exit_time': row['timestamp'], 'pnl': net, 'reason': 'take_profit'})
                position = None
                continue

            # 锁利 4%
            if pnl_pct >= 0.04 and pnl_pct < position['max_profit']:
                net = pnl_pct - fee * 2
                balance *= (1 + net)
                trades.append({**position, 'exit_price': price, 'exit_time': row['timestamp'], 'pnl': net, 'reason': 'lock_profit'})
                position = None
                continue

            # 信号退出
            if side == 'long':
                exit_signal = (
                    (row['macd'] < row['macd_signal'] and row['macd_hist'] < 0) or
                    (row['rsi'] > 70) or
                    (price > row['bb_upper'])
                )
            else:
                exit_signal = (
                    (row['macd'] > row['macd_signal'] and row['macd_hist'] > 0) or
                    (row['rsi'] < 30) or
                    (price < row['bb_lower'])
                )

            if exit_signal:
                net = pnl_pct - fee * 2
                balance *= (1 + net)
                trades.append({**position, 'exit_price': price, 'exit_time': row['timestamp'], 'pnl': net, 'reason': 'signal'})
                position = None
                continue

        # 开仓
        if position is None:
            # 做多
            if (row['adx'] > 15 and
                row['plus_di'] > row['minus_di'] and
                row['ema5'] > row['ema13'] > row['ema34'] and
                row['macd'] > row['macd_signal'] and row['macd_hist'] > 0 and
                40 < row['rsi'] < 65 and
                row['volume'] > row['volume_ema'] * 0.5 and
                price > row['ema5'] and
                row['ema_f_slope'] > 0 and
                price > df.iloc[i-1]['open']):  # 阳线

                position = {'side': 'long', 'entry_price': price, 'entry_time': row['timestamp'], 'max_profit': 0}

            # 做空
            elif (row['adx'] > 15 and
                  row['minus_di'] > row['plus_di'] and
                  row['ema5'] < row['ema13'] < row['ema34'] and
                  row['macd'] < row['macd_signal'] and row['macd_hist'] < 0 and
                  35 < row['rsi'] < 60 and
                  row['volume'] > row['volume_ema'] * 0.5 and
                  price < row['ema5'] and
                  row['ema_f_slope'] < 0 and
                  price < df.iloc[i-1]['open']):  # 阴线

                position = {'side': 'short', 'entry_price': price, 'entry_time': row['timestamp'], 'max_profit': 0}

    # 平掉未关闭的仓位
    if position:
        last_price = df.iloc[-1]['close']
        side = position['side']
        pnl_pct = ((last_price - position['entry_price']) / position['entry_price']) * leverage if side == 'long' else ((position['entry_price'] - last_price) / position['entry_price']) * leverage
        net = pnl_pct - fee * 2
        balance *= (1 + net)
        trades.append({**position, 'exit_price': last_price, 'exit_time': df.iloc[-1]['timestamp'], 'pnl': net, 'reason': 'end'})

    # 统计
    print(f"\n{'='*60}")
    print(f"BTC激进策略 V5 回测结果")
    print(f"{'='*60}")
    print(f"起始资金: {initial_balance} USDT | 杠杆: {leverage}x")
    print(f"最终资金: {balance:.2f} USDT")
    print(f"总收益: {(balance/initial_balance-1)*100:.2f}%")
    print(f"总交易: {len(trades)}笔")

    wins = [t for t in trades if t['pnl'] > 0]
    losses = [t for t in trades if t['pnl'] <= 0]
    print(f"盈利: {len(wins)}笔 | 亏损: {len(losses)}笔")
    print(f"胜率: {len(wins)/len(trades)*100:.1f}%" if trades else "无交易")

    if wins:
        avg_win = np.mean([t['pnl'] for t in wins])
        avg_loss = np.mean([t['pnl'] for t in losses]) if losses else 0
        print(f"平均盈利: {avg_win*100:.2f}% | 平均亏损: {avg_loss*100:.2f}%")
        print(f"盈亏比: {abs(avg_win/avg_loss):.2f}" if avg_loss != 0 else "")

    max_balance = initial_balance
    max_dd = 0
    for t in trades:
        max_balance = max(max_balance, max_balance * (1 + t['pnl']))
        dd = (max_balance - balance) / max_balance
        max_dd = max(max_dd, dd)
    print(f"最大回撤: {max_dd*100:.2f}%")

    # 退出原因统计
    reasons = {}
    for t in trades:
        r = t['reason']
        reasons[r] = reasons.get(r, 0) + 1
    print(f"\n退出原因: {reasons}")

    # 按月统计
    print(f"\n月度收益:")
    monthly = {}
    for t in trades:
        m = t['exit_time'].strftime('%Y-%m')
        if m not in monthly:
            monthly[m] = 1
        monthly[m] *= (1 + t['pnl'])
    for m, v in sorted(monthly.items()):
        print(f"  {m}: {(v-1)*100:+.2f}%")

    # 100U复利模拟
    print(f"\n{'='*60}")
    print(f"100U复利模拟（实际回测收益）:")
    b = 100
    for t in trades:
        b *= (1 + t['pnl'])
    print(f"100U -> {b:.2f}U")

    await exchange.close()

asyncio.run(run())
