"""
BTC AI交易系统 - 核心交易引擎
情绪分析 + 技术指标 + AI决策 + 自动下单
"""

import os
import json
import time
import logging
from datetime import datetime, timedelta
from pathlib import Path

import ccxt.async_support as ccxt
import numpy as np
import pandas as pd
import asyncio

# ===== 配置 =====
CONFIG_PATH = Path(__file__).parent / 'trading_config.json'
STATE_PATH = Path(__file__).parent / 'trading_state.json'

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler(Path(__file__).parent / 'trading_bot.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
log = logging.getLogger('BTC-BOT')


def load_config():
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH) as f:
            return json.load(f)
    # 默认配置
    return {
        'api_key': '',
        'api_secret': '',
        'proxy': 'http://127.0.0.1:7890',
        'leverage': 5,
        'max_position_pct': 0.8,  # 最多用80%资金
        'dry_run': True,  # 默认模拟
        'signal_threshold': 8,  # 信号强度>=8才开仓（原7，提高门槛减少假信号）
        'max_open_positions': 1,
        'default_stoploss_pct': 2.5,  # 2.5%止损（原2%，给更多空间）
        'default_takeprofit_pct': 5.0,  # 5%止盈
        'check_interval_minutes': 30,
        'signal_reversal_threshold': 5,  # 信号反转>=5才平仓（原3，避免微弱反转就平）
        'cooldown_after_loss_minutes': 60,  # 亏损后冷却60分钟（原无）
        'trailing_start_pct': 2.0,  # 盈利2%启动追踪（新增）
        'trailing_distance_pct': 1.0,  # 追踪距离1%（新增）
    }


def load_state():
    if STATE_PATH.exists():
        with open(STATE_PATH, encoding='utf-8') as f:
            return json.load(f)
    return {
        'position': None,  # {side, entry_price, size, stoploss, takeprofit, entry_time}
        'last_signal': None,
        'last_check': None,
        'trade_history': [],
        'daily_pnl': [],
    }


def save_state(state):
    with open(STATE_PATH, 'w', encoding='utf-8') as f:
        json.dump(state, f, ensure_ascii=False, indent=2, default=str)


class BtcAiTrader:
    def __init__(self):
        self.config = load_config()
        self.state = load_state()
        self.exchange = None

    async def init_exchange(self):
        self.exchange = ccxt.binance({
            'apiKey': self.config['api_key'],
            'secret': self.config['api_secret'],
            'enableRateLimit': True,
            'options': {'defaultType': 'future'},
            'aiohttp_proxy': self.config['proxy'],
        })
        if self.config['dry_run']:
            log.info("🔍 模拟模式 - 不会真实下单")
        else:
            log.info("⚠️ 实盘模式 - 会真实下单！")

    async def close(self):
        if self.exchange:
            await self.exchange.close()

    # ===== 1. 技术分析 =====
    async def get_technical_analysis(self):
        """获取技术指标分析，返回评分 -10 到 +10"""
        try:
            # 获取最近200根15分钟K线
            since = int((datetime.utcnow() - timedelta(hours=50)).timestamp() * 1000)
            ohlcv = await self.exchange.fetch_ohlcv('BTC/USDT', '15m', since=since, limit=200)
            df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])

            # EMA
            df['ema9'] = df['close'].ewm(span=9).mean()
            df['ema21'] = df['close'].ewm(span=21).mean()
            df['ema50'] = df['close'].ewm(span=50).mean()

            # RSI
            delta = df['close'].diff()
            gain = delta.where(delta > 0, 0).rolling(14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
            rs = gain / loss
            df['rsi'] = 100 - (100 / (1 + rs))

            # MACD
            ema12 = df['close'].ewm(span=12).mean()
            ema26 = df['close'].ewm(span=26).mean()
            df['macd'] = ema12 - ema26
            df['macd_signal'] = df['macd'].ewm(span=9).mean()
            df['macd_hist'] = df['macd'] - df['macd_signal']

            # ATR
            tr = pd.concat([
                df['high'] - df['low'],
                (df['high'] - df['close'].shift()).abs(),
                (df['low'] - df['close'].shift()).abs()
            ], axis=1).max(axis=1)
            df['atr'] = tr.rolling(14).mean()

            # 布林带
            df['bb_mid'] = df['close'].rolling(20).mean()
            bb_std = df['close'].rolling(20).std()
            df['bb_upper'] = df['bb_mid'] + 2 * bb_std
            df['bb_lower'] = df['bb_mid'] - 2 * bb_std

            # 成交量
            df['vol_ema'] = df['volume'].ewm(span=20).mean()

            # ADX趋势强度（新增）
            high = df['high']
            low = df['low']
            close = df['close']
            plus_dm = high.diff()
            minus_dm = -low.diff()
            plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
            minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)
            tr = pd.concat([
                high - low,
                (high - close.shift()).abs(),
                (low - close.shift()).abs()
            ], axis=1).max(axis=1)
            atr_val = tr.rolling(14).mean()
            plus_di = 100 * (plus_dm.rolling(14).mean() / atr_val)
            minus_di = 100 * (minus_dm.rolling(14).mean() / atr_val)
            dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
            df['adx'] = dx.rolling(14).mean()
            df['plus_di'] = plus_di
            df['minus_di'] = minus_di

            last = df.iloc[-1]
            prev = df.iloc[-2]
            score = 0
            signals = []

            price = last['close']

            # EMA趋势 (权重2)
            if last['ema9'] > last['ema21'] > last['ema50']:
                score += 2
                signals.append("EMA多头排列(+2)")
            elif last['ema9'] < last['ema21'] < last['ema50']:
                score -= 2
                signals.append("EMA空头排列(-2)")

            # MACD (权重2)
            if last['macd'] > last['macd_signal'] and last['macd_hist'] > 0:
                if prev['macd_hist'] < 0:
                    score += 2
                    signals.append("MACD金叉(+2)")
                else:
                    score += 1
                    signals.append("MACD多头(+1)")
            elif last['macd'] < last['macd_signal'] and last['macd_hist'] < 0:
                if prev['macd_hist'] > 0:
                    score -= 2
                    signals.append("MACD死叉(-2)")
                else:
                    score -= 1
                    signals.append("MACD空头(-1)")

            # RSI (权重1-2)
            rsi = last['rsi']
            if rsi < 25:
                score += 2
                signals.append(f"RSI超卖{rsi:.0f}(+2)")
            elif rsi < 35:
                score += 1
                signals.append(f"RSI偏低{rsi:.0f}(+1)")
            elif rsi > 75:
                score -= 2
                signals.append(f"RSI超买{rsi:.0f}(-2)")
            elif rsi > 65:
                score -= 1
                signals.append(f"RSI偏高{rsi:.0f}(-1)")

            # 布林带 (权重1)
            if price < last['bb_lower']:
                score += 1
                signals.append("触及布林下轨(+1)")
            elif price > last['bb_upper']:
                score -= 1
                signals.append("触及布林上轨(-1)")

            # 成交量 (权重1，改进：缩量假突破减分，放量加分)
            vol_ratio = last['volume'] / last['vol_ema'] if last['vol_ema'] > 0 else 1
            if vol_ratio > 1.5:
                score += 1
                signals.append(f"放量{vol_ratio:.1f}倍(+1)")
            elif vol_ratio < 0.5:
                score -= 1
                signals.append(f"缩量{vol_ratio:.1f}倍(-1)")

            # 价格与EMA关系 (权重1)
            if price > last['ema9'] > prev['close']:
                score += 1
                signals.append("价格突破EMA9(+1)")
            elif price < last['ema9'] < prev['close']:
                score -= 1
                signals.append("价格跌破EMA9(-1)")

            # ADX趋势强度（新增，权重2）
            adx_val = last.get('adx', 0)
            if pd.notna(adx_val):
                if adx_val > 30:
                    # 强趋势，DI方向加分
                    if last['plus_di'] > last['minus_di']:
                        score += 2
                        signals.append(f"强上升趋势ADX={adx_val:.0f}(+2)")
                    else:
                        score -= 2
                        signals.append(f"强下降趋势ADX={adx_val:.0f}(-2)")
                elif adx_val < 15:
                    # 无趋势，震荡市减分（避免在震荡市开仓）
                    score -= 1
                    signals.append(f"无趋势ADX={adx_val:.0f}(-1)")

            # 限制范围
            score = max(-10, min(10, score))

            return {
                'score': score,
                'signals': signals,
                'price': price,
                'rsi': round(rsi, 1),
                'macd_hist': round(last['macd_hist'], 2),
                'atr': round(last['atr'], 2),
                'bb_upper': round(last['bb_upper'], 2),
                'bb_lower': round(last['bb_lower'], 2),
                'ema9': round(last['ema9'], 2),
                'ema21': round(last['ema21'], 2),
                'ema50': round(last['ema50'], 2),
                'vol_ratio': round(vol_ratio, 2),
            }
        except Exception as e:
            log.error(f"技术分析失败: {e}")
            return {'score': 0, 'signals': [f"分析失败: {e}"], 'price': 0}

    # ===== 2. 市场情绪 =====
    async def get_market_sentiment(self):
        """获取市场情绪数据，返回评分 -5 到 +5"""
        score = 0
        signals = []

        try:
            # 恐惧贪婪指数
            import aiohttp
            async with aiohttp.ClientSession() as session:
                async with session.get(
                    'https://api.alternative.me/fng/?limit=1',
                    proxy=self.config['proxy']
                ) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        fng = int(data['data'][0]['value'])
                        classification = data['data'][0]['value_classification']
                        if fng <= 20:
                            score += 3
                            signals.append(f"极度恐惧({fng})(+3)🔥抄底机会")
                        elif fng <= 35:
                            score += 2
                            signals.append(f"恐惧({fng})(+2)")
                        elif fng <= 45:
                            score += 1
                            signals.append(f"偏恐惧({fng})(+1)")
                        elif fng >= 80:
                            score -= 3
                            signals.append(f"极度贪婪({fng})(-3)⚠️危险")
                        elif fng >= 65:
                            score -= 2
                            signals.append(f"贪婪({fng})(-2)")
                        elif fng >= 55:
                            score -= 1
                            signals.append(f"偏贪婪({fng})(-1)")
                        else:
                            signals.append(f"中性({fng})")
        except Exception as e:
            signals.append(f"恐贪指数获取失败: {e}")

        try:
            # 资金费率 (funding rate)
            ticker = await self.exchange.fetch_funding_rate('BTC/USDT:USDT')
            fr = ticker.get('fundingRate', 0)
            if fr > 0.001:  # 0.1%
                score -= 1
                signals.append(f"资金费率高{fr*100:.4f}%(-1)多头拥挤")
            elif fr < -0.0005:  # -0.05%
                score += 1
                signals.append(f"资金费率负{fr*100:.4f}%(+1)空头拥挤")
            else:
                signals.append(f"资金费率正常{fr*100:.4f}%")
        except Exception as e:
            signals.append(f"资金费率获取失败: {e}")

        try:
            # BTC 24h涨跌
            ticker = await self.exchange.fetch_ticker('BTC/USDT')
            change_24h = ticker.get('percentage', 0)
            if change_24h > 5:
                score -= 1
                signals.append(f"24h涨{change_24h:.1f}%(-1)追高风险")
            elif change_24h < -5:
                score += 1
                signals.append(f"24h跌{change_24h:.1f}%(+1)反弹机会")
            else:
                signals.append(f"24h变动{change_24h:.1f}%")
        except Exception as e:
            signals.append(f"行情获取失败: {e}")

        return {
            'score': max(-5, min(5, score)),
            'signals': signals,
        }

    # ===== 3. 新闻情绪 =====
    async def get_news_sentiment(self):
        """抓取加密货币新闻，AI分析情绪，返回评分 -5 到 +5"""
        import aiohttp

        score = 0
        news_items = []

        sources = [
            ('https://api.coingecko.com/api/v3/news', 'coingecko'),
        ]

        for url, source in sources:
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.get(url, proxy=self.config['proxy']) as resp:
                        if resp.status == 200:
                            data = await resp.json()
                            if source == 'coingecko':
                                for item in data.get('data', [])[:5]:
                                    news_items.append(item.get('title', ''))
            except:
                pass

        # 关键词情绪分析
        bullish_words = ['涨', 'bullish', 'rally', 'surge', 'breakout', 'adopt', '批准', 'ETF', '看涨', '突破', '反弹']
        bearish_words = ['跌', 'bearish', 'crash', 'dump', 'ban', '监管', 'hack', '看跌', '暴跌', '崩盘', 'SEC']

        for title in news_items:
            title_lower = title.lower()
            for w in bullish_words:
                if w in title_lower:
                    score += 1
                    break
            for w in bearish_words:
                if w in title_lower:
                    score -= 1
                    break

        # 如果没拿到新闻
        if not news_items:
            return {'score': 0, 'signals': ['未获取到新闻'], 'news': []}

        return {
            'score': max(-5, min(5, score)),
            'signals': [f"新闻情绪: {'偏多' if score > 0 else '偏空' if score < 0 else '中性'}"],
            'news': news_items[:5],
        }

    # ===== 4. AI决策 =====
    async def make_decision(self):
        """综合所有分析，做出交易决策"""
        log.info("📊 开始分析...")

        # 并行获取所有数据
        tech, sentiment, news = await asyncio.gather(
            self.get_technical_analysis(),
            self.get_market_sentiment(),
            self.get_news_sentiment(),
        )

        # 加权综合
        total_score = tech['score'] * 2 + sentiment['score'] * 1.5 + news['score'] * 1
        total_score = round(total_score, 1)

        all_signals = tech['signals'] + sentiment['signals'] + news['signals']

        # 决策
        threshold = self.config['signal_threshold']
        decision = 'HOLD'
        side = None
        confidence = abs(total_score) / 15 * 100  # 归一化到百分比

        if total_score >= threshold:
            decision = 'LONG'
            side = 'long'
        elif total_score <= -threshold:
            decision = 'SHORT'
            side = 'short'

        report = {
            'time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'price': tech['price'],
            'total_score': total_score,
            'decision': decision,
            'confidence': round(confidence, 1),
            'side': side,
            'tech_score': tech['score'],
            'sentiment_score': sentiment['score'],
            'news_score': news['score'],
            'signals': all_signals,
            'news': news.get('news', []),
            'indicators': {
                'rsi': tech.get('rsi'),
                'atr': tech.get('atr'),
                'macd_hist': tech.get('macd_hist'),
                'ema9': tech.get('ema9'),
                'ema21': tech.get('ema21'),
            },
        }

        self.state['last_signal'] = report
        self.state['last_check'] = datetime.now().isoformat()
        save_state(self.state)

        log.info(f"🎯 综合评分: {total_score} | 决策: {decision} | 信心: {confidence}%")
        for s in all_signals:
            log.info(f"  · {s}")

        return report

    # ===== 5. 交易执行 =====
    async def execute_trade(self, decision):
        """根据决策执行交易"""
        position = self.state['position']
        price = decision['price']

        if decision['decision'] == 'HOLD':
            # 检查是否需要平仓（信号反转，门槛提高到5）
            reversal_threshold = self.config.get('signal_reversal_threshold', 5)
            if position:
                side = position['side']
                if side == 'long' and decision['total_score'] < -reversal_threshold:
                    log.info(f"📉 多头信号减弱({decision['total_score']}<-{reversal_threshold})，平仓")
                    await self.close_position(price, 'signal_reversal')
                elif side == 'short' and decision['total_score'] > reversal_threshold:
                    log.info(f"📈 空头信号减弱({decision['total_score']}>{reversal_threshold})，平仓")
                    await self.close_position(price, 'signal_reversal')
            return None

        side = decision['side']

        # 已有持仓
        if position:
            if position['side'] == side:
                log.info(f"已有{side}仓位，不加仓")
                return None
            else:
                # 反转 - 先平再开
                log.info(f"🔄 信号反转 {position['side']}→{side}")
                await self.close_position(price, 'reversal')

        # 计算仓位
        balance = await self.get_balance()
        if balance <= 0:
            log.error("余额不足")
            return None

        leverage = self.config['leverage']
        position_size_usdt = balance * self.config['max_position_pct']
        atr = decision['indicators'].get('atr', 0)

        # ATR动态止损（2倍ATR，原1.5倍太紧）
        if atr and atr > 0:
            stoploss_pct = min((atr * 2.0) / price * 100, 5.0)
            stoploss_pct = max(stoploss_pct, 1.5)  # 最少1.5%（原1%）
        else:
            stoploss_pct = self.config['default_stoploss_pct']

        takeprofit_pct = stoploss_pct * 3  # 盈亏比3:1

        if side == 'long':
            stoploss_price = round(price * (1 - stoploss_pct / 100), 2)
            takeprofit_price = round(price * (1 + takeprofit_pct / 100), 2)
        else:
            stoploss_price = round(price * (1 + stoploss_pct / 100), 2)
            takeprofit_price = round(price * (1 - takeprofit_pct / 100), 2)

        log.info(f"{'🟢' if side == 'long' else '🔴'} 开仓信号:")
        log.info(f"  方向: {side}")
        log.info(f"  价格: {price}")
        log.info(f"  仓位: {position_size_usdt:.2f} USDT (杠杆{leverage}x)")
        log.info(f"  止损: {stoploss_price} ({stoploss_pct:.1f}%)")
        log.info(f"  止盈: {takeprofit_price} ({takeprofit_pct:.1f}%)")

        if self.config['dry_run']:
            log.info("  [模拟] 不实际下单")
            self.state['position'] = {
                'side': side,
                'entry_price': price,
                'size': position_size_usdt,
                'stoploss': stoploss_price,
                'takeprofit': takeprofit_price,
                'entry_time': datetime.now().isoformat(),
                'leverage': leverage,
                'highest_price': price,  # 追踪止盈用（新增）
                'lowest_price': price,   # 追踪止盈用（新增）
            }
            save_state(self.state)
            return {
                'action': 'open',
                'side': side,
                'price': price,
                'stoploss': stoploss_price,
                'takeprofit': takeprofit_price,
                'size': position_size_usdt,
                'dry_run': True,
            }
        else:
            try:
                # 设置杠杆
                await self.exchange.set_leverage(leverage, 'BTC/USDT:USDT')
                
                # 下单
                order_type = 'market'
                amount = position_size_usdt / price
                
                if side == 'long':
                    order = await self.exchange.create_market_buy_order(
                        'BTC/USDT:USDT', amount
                    )
                else:
                    order = await self.exchange.create_market_sell_order(
                        'BTC/USDT:USDT', amount
                    )

                log.info(f"  ✅ 下单成功: {order['id']}")

                self.state['position'] = {
                    'side': side,
                    'entry_price': price,
                    'size': position_size_usdt,
                    'stoploss': stoploss_price,
                    'takeprofit': takeprofit_price,
                    'entry_time': datetime.now().isoformat(),
                    'leverage': leverage,
                    'order_id': order['id'],
                }
                save_state(self.state)

                return {
                    'action': 'open',
                    'side': side,
                    'price': price,
                    'stoploss': stoploss_price,
                    'takeprofit': takeprofit_price,
                    'size': position_size_usdt,
                    'order_id': order['id'],
                }
            except Exception as e:
                log.error(f"  ❌ 下单失败: {e}")
                return None

    async def close_position(self, price, reason='manual'):
        """平仓"""
        position = self.state['position']
        if not position:
            return None

        side = position['side']
        entry = position['entry_price']
        leverage = position.get('leverage', self.config['leverage'])

        if side == 'long':
            pnl_pct = (price - entry) / entry * leverage * 100
        else:
            pnl_pct = (entry - price) / entry * leverage * 100

        log.info(f"{'🟢' if side == 'long' else '🔴'} 平仓: {reason}")
        log.info(f"  入场: {entry} → 出场: {price}")
        log.info(f"  收益: {pnl_pct:+.2f}%")

        if not self.config['dry_run'] and position.get('order_id'):
            try:
                amount = position['size'] / entry
                if side == 'long':
                    await self.exchange.create_market_sell_order('BTC/USDT:USDT', amount)
                else:
                    await self.exchange.create_market_buy_order('BTC/USDT:USDT', amount)
                log.info("  ✅ 平仓成功")
            except Exception as e:
                log.error(f"  ❌ 平仓失败: {e}")

        trade = {
            'entry_time': position['entry_time'],
            'exit_time': datetime.now().isoformat(),
            'side': side,
            'entry': entry,
            'exit': price,
            'pnl_pct': round(pnl_pct, 2),
            'reason': reason,
        }
        self.state['trade_history'].append(trade)
        self.state['position'] = None
        save_state(self.state)

        return trade

    async def get_balance(self):
        """获取USDT余额"""
        if self.config['dry_run']:
            # 模拟余额
            if self.state['trade_history']:
                balance = 500
                for t in self.state['trade_history']:
                    balance *= (1 + t['pnl_pct'] / 100)
                return balance
            return 500

        try:
            balance = await self.exchange.fetch_balance()
            return balance.get('USDT', {}).get('free', 0)
        except:
            return 0

    # ===== 6. 生成报告 =====
    def generate_report(self, decision):
        """生成可读的交易报告"""
        lines = []
        lines.append("📊 ===== BTC AI 交易系统 =====")
        lines.append(f"⏰ {decision['time']}")
        lines.append(f"💰 BTC价格: ${decision['price']:,.2f}")
        lines.append("")
        lines.append(f"🎯 综合评分: {decision['total_score']:+.1f}/15")
        lines.append(f"   技术面: {decision['tech_score']:+d}/10")
        lines.append(f"   情绪面: {decision['sentiment_score']:+.1f}/5")
        lines.append(f"   新闻面: {decision['news_score']:+d}/5")

        decision_map = {'LONG': '🟢 做多', 'SHORT': '🔴 做空', 'HOLD': '⏸️ 观望'}
        lines.append(f"\n📌 决策: {decision_map.get(decision['decision'], decision['decision'])}")
        lines.append(f"   信心度: {decision['confidence']}%")

        position = self.state['position']
        if position:
            pnl = 0
            if position['side'] == 'long':
                pnl = (decision['price'] - position['entry_price']) / position['entry_price'] * position.get('leverage', 5) * 100
            else:
                pnl = (position['entry_price'] - decision['price']) / position['entry_price'] * position.get('leverage', 5) * 100
            lines.append(f"\n📈 当前持仓: {position['side']}")
            lines.append(f"   入场价: ${position['entry_price']:,.2f}")
            lines.append(f"   未实现盈亏: {pnl:+.2f}%")
            lines.append(f"   止损: ${position['stoploss']:,.2f}")
            lines.append(f"   止盈: ${position['takeprofit']:,.2f}")
        else:
            lines.append(f"\n📈 当前无持仓")

        lines.append(f"\n🔍 信号详情:")
        for s in decision['signals']:
            lines.append(f"   · {s}")

        if decision.get('news'):
            lines.append(f"\n📰 热门新闻:")
            for n in decision['news'][:3]:
                lines.append(f"   · {n}")

        # 历史统计
        history = self.state['trade_history']
        if history:
            wins = [t for t in history if t['pnl_pct'] > 0]
            total = len(history)
            lines.append(f"\n📋 交易统计: {total}笔 | 胜率 {len(wins)/total*100:.0f}%")
            lines.append(f"   最近5笔:")
            for t in history[-5:]:
                emoji = "✅" if t['pnl_pct'] > 0 else "❌"
                lines.append(f"   {emoji} {t['side']} {t['pnl_pct']:+.2f}% ({t['reason']})")

        return '\n'.join(lines)

    # ===== 7. 实时数据采集（价格每15秒，新闻/情绪每60秒） =====
    async def fetch_realtime_data(self):
        """价格每15秒查，新闻+恐贪指数每60秒刷新（防限流）"""
        try:
            await self.init_exchange()
            try:
                # 实时价格（每次都查）
                ticker = await self.exchange.fetch_ticker('BTC/USDT')
                price = ticker.get('last', 0)

                rt = self.state.get('realtime', {})
                now = datetime.now()

                # 新闻+恐贪指数：每60秒才刷新
                last_news_time = rt.get('news_time', '')
                need_refresh = True
                if last_news_time:
                    try:
                        elapsed = (now - datetime.fromisoformat(last_news_time)).total_seconds()
                        need_refresh = elapsed >= 60
                    except:
                        need_refresh = True

                if need_refresh:
                    news = await self.get_news_sentiment()
                    sentiment = await self.get_market_sentiment()
                else:
                    news = rt.get('news', {'score': 0, 'signals': [], 'news': []})
                    sentiment = rt.get('sentiment', {'score': 0, 'signals': []})

                self.state['realtime'] = {
                    'price': price,
                    'news': news,
                    'sentiment': sentiment,
                    'news_time': now.isoformat(),
                    'update_time': now.isoformat(),
                }
                save_state(self.state)
                log.info(f"📡 BTC ${price:,.2f} | 新闻:{news['score']:+d} | 情绪:{sentiment['score']:+.1f}{'' if need_refresh else ' (缓存)'}")
            finally:
                await self.close()
        except Exception as e:
            log.error(f"实时数据采集失败: {e}")

    # ===== 8. 持仓监控（每分钟） =====
    async def monitor_position(self):
        """每分钟检查持仓的止损止盈+trailing stop"""
        position = self.state['position']
        if not position:
            return None

        rt = self.state.get('realtime', {})
        price = rt.get('price', 0)
        if not price:
            return None

        action = None
        leverage = position.get('leverage', 5)

        # 计算浮动盈亏
        if position['side'] == 'long':
            pnl = (price - position['entry_price']) / position['entry_price'] * leverage * 100
        else:
            pnl = (position['entry_price'] - price) / position['entry_price'] * leverage * 100

        # Trailing stop（新增：盈利到一定幅度后动态移动止损）
        trailing_start = self.config.get('trailing_start_pct', 2.0)
        trailing_dist = self.config.get('trailing_distance_pct', 1.0)

        if pnl >= trailing_start:
            # 更新最高/最低价
            if position['side'] == 'long':
                position['highest_price'] = max(position.get('highest_price', price), price)
                # 追踪止损 = 最高价回落trailing_dist%
                trailing_sl_price = position['highest_price'] * (1 - trailing_dist / 100)
                if price <= trailing_sl_price and trailing_sl_price > position['entry_price']:
                    action = 'trailing_stop'
                    log.info(f"📈 追踪止损触发 | 最高${position['highest_price']:,.2f} → 当前${price:,.2f}")
            else:
                position['lowest_price'] = min(position.get('lowest_price', price), price)
                trailing_sl_price = position['lowest_price'] * (1 + trailing_dist / 100)
                if price >= trailing_sl_price and trailing_sl_price < position['entry_price']:
                    action = 'trailing_stop'
                    log.info(f"📉 追踪止损触发 | 最低${position['lowest_price']:,.2f} → 当前${price:,.2f}")
            save_state(self.state)

        # 固定止损止盈检查
        if not action:
            if position['side'] == 'long':
                if price <= position['stoploss']:
                    action = 'stoploss'
                elif price >= position['takeprofit']:
                    action = 'takeprofit'
            else:
                if price >= position['stoploss']:
                    action = 'stoploss'
                elif price <= position['takeprofit']:
                    action = 'takeprofit'

        if action:
            await self.init_exchange()
            try:
                trade = await self.close_position(price, action)
            finally:
                await self.close()
            return trade

        # 信号反转平仓（实时监控，门槛提高到7）
        sentiment = rt.get('sentiment', {})
        news = rt.get('news', {})
        quick_score = sentiment.get('score', 0) + news.get('score', 0)

        if position['side'] == 'long' and quick_score <= -7:
            log.warning(f"⚠️ 情绪急转看空({quick_score}<=-7)，紧急平多")
            await self.init_exchange()
            try:
                trade = await self.close_position(price, 'emergency_sentiment')
            finally:
                await self.close()
            return trade
        elif position['side'] == 'short' and quick_score >= 7:
            log.warning(f"⚠️ 情绪急转看多({quick_score}>=7)，紧急平空")
            await self.init_exchange()
            try:
                trade = await self.close_position(price, 'emergency_sentiment')
            finally:
                await self.close()
            return trade

        log.info(f"📈 持仓监控 | {position['side']} | ${price:,.2f} | 浮盈: {pnl:+.2f}% | SL:${position['stoploss']:,.2f} TP:${position['takeprofit']:,.2f}")
        return None

    # ===== 9. 交易决策（每30分钟） =====
    async def run_decision_cycle(self):
        """每30分钟执行一次完整分析+交易决策"""
        log.info("=" * 50)
        log.info(f"🎯 决策周期 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

        await self.init_exchange()
        try:
            decision = await self.make_decision()
            await self.execute_trade(decision)

            report = self.generate_report(decision)
            report_path = Path(__file__).parent / 'latest_report.txt'
            report_path.write_text(report, encoding='utf-8')
            log.info(f"\n{report}")
            return report
        finally:
            await self.close()

    # ===== 10. 主循环 =====
    async def run_loop(self):
        """双层循环：数据每分钟，决策每30分钟"""
        log.info("🚀 BTC AI交易系统启动")
        log.info(f"📡 数据采集: 每1分钟")
        log.info(f"🎯 交易决策: 每{self.config['check_interval_minutes']}分钟")
        log.info(f"{'🔍 模拟模式' if self.config['dry_run'] else '⚠️ 实盘模式'}")

        decision_counter = 0

        while True:
            try:
                # 每分钟：采集数据 + 监控持仓
                await self.fetch_realtime_data()
                trade = await self.monitor_position()

                if trade:
                    report = self.generate_report(self.state.get('last_signal', {'price': 0, 'total_score': 0, 'decision': 'HOLD', 'confidence': 0, 'tech_score': 0, 'sentiment_score': 0, 'news_score': 0, 'signals': [], 'news': [], 'time': '', 'indicators': {}}))
                    log.info(f"\n{report}")

                # 每30分钟：完整决策
                decision_counter += 1
                if decision_counter >= self.config['check_interval_minutes']:
                    decision_counter = 0

                    # 冷却期检查：如果最近一笔交易是亏损的，跳过决策
                    cooldown = self.config.get('cooldown_after_loss_minutes', 60)
                    in_cooldown = False
                    if cooldown > 0 and self.state['trade_history']:
                        last_trade = self.state['trade_history'][-1]
                        try:
                            exit_time = datetime.fromisoformat(last_trade['exit_time'])
                            elapsed = (datetime.now() - exit_time).total_seconds() / 60
                            if last_trade['pnl_pct'] < 0 and elapsed < cooldown:
                                log.info(f"⏳ 亏损冷却期: 距上次亏损{elapsed:.0f}分钟，需等待{cooldown}分钟")
                                in_cooldown = True
                        except:
                            pass

                    if not in_cooldown:
                        await self.run_decision_cycle()

            except Exception as e:
                log.error(f"循环出错: {e}")

            await asyncio.sleep(15)  # 每15秒循环


if __name__ == '__main__':
    trader = BtcAiTrader()
    asyncio.run(trader.run_loop())
