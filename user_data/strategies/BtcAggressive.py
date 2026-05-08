"""
BTC激进策略 V6 - 短波段捕捉
核心：15分钟级别，5倍杠杆（原10倍太脆弱），快进快出但不过度频繁
V6改动：
  - 杠杆从10x降到5x（10x下BTC 0.3%波动即止损，生存率极低）
  - ADX门槛从15提高到20，减少震荡市噪音
  - trailing从1%→2%启动，追踪0.8%→1%，给利润奔跑空间
  - 退出条件从OR改为AND组合（避免单一指标假信号就退出）
  - 加入布林带宽度过滤低波动
  - 加入大周期EMA过滤（100EMA判断大趋势方向）
  - custom_stoploss: 2倍ATR最大3%，盈利后阶梯收紧
  - 锁利从4%→3%，止盈从8%→6%（匹配5倍杠杆）
目标：胜率 > 55%, profit_factor > 1.3, 月交易15-30笔
"""

from datetime import datetime
from freqtrade.strategy import IStrategy, IntParameter, DecimalParameter
from freqtrade.persistence import Trade
from pandas import DataFrame
import talib.abstract as ta


class BtcAggressive(IStrategy):
    INTERFACE_VERSION = 3
    timeframe = '15m'
    can_short = True
    max_open_trades = 1

    # 3%止损（配合5倍杠杆，实际BTC波动1.5%才止损）
    stoploss = -0.03

    minimal_roi = {
        "0": 100,
    }

    # trailing: 盈利2%启动，追踪1%（给足空间）
    trailing_stop = True
    trailing_stop_positive = 0.01
    trailing_stop_positive_offset = 0.02
    trailing_only_offset_is_reached = True

    use_exit_signal = True
    exit_profit_only = False
    exit_profit_offset = 0.003

    startup_candle_count = 150

    # 5倍杠杆（V6从10x降低）
    leverage_num = 5

    # EMA
    ema_fast = IntParameter(3, 12, default=5, space="buy", optimize=True)
    ema_mid = IntParameter(10, 25, default=13, space="buy", optimize=True)
    ema_slow = IntParameter(20, 50, default=34, space="buy", optimize=True)

    # RSI
    rsi_period = IntParameter(5, 15, default=7, space="buy", optimize=True)
    rsi_long_max = IntParameter(55, 75, default=65, space="buy", optimize=True)
    rsi_short_min = IntParameter(25, 45, default=35, space="sell", optimize=True)

    # MACD
    macd_fast = IntParameter(5, 10, default=6, space="buy", optimize=True)
    macd_slow = IntParameter(13, 25, default=19, space="buy", optimize=True)
    macd_signal = IntParameter(3, 8, default=5, space="buy", optimize=True)

    # ADX - 提高到20过滤震荡
    adx_period = IntParameter(7, 15, default=10, space="buy", optimize=True)
    adx_threshold = IntParameter(15, 30, default=20, space="buy", optimize=True)

    # ATR
    atr_period = IntParameter(7, 14, default=10, space="buy", optimize=True)

    # 成交量
    volume_factor = DecimalParameter(0.3, 1.0, default=0.6, decimals=1, space="buy", optimize=True)

    # 退出
    exit_rsi_long = IntParameter(65, 85, default=75, space="sell", optimize=True)
    exit_rsi_short = IntParameter(15, 35, default=25, space="sell", optimize=True)

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe['ema_f'] = ta.EMA(dataframe, timeperiod=self.ema_fast.value)
        dataframe['ema_m'] = ta.EMA(dataframe, timeperiod=self.ema_mid.value)
        dataframe['ema_s'] = ta.EMA(dataframe, timeperiod=self.ema_slow.value)
        # 大周期EMA过滤
        dataframe['ema_100'] = ta.EMA(dataframe, timeperiod=100)

        dataframe['adx'] = ta.ADX(dataframe, timeperiod=self.adx_period.value)
        dataframe['plus_di'] = ta.PLUS_DI(dataframe, timeperiod=self.adx_period.value)
        dataframe['minus_di'] = ta.MINUS_DI(dataframe, timeperiod=self.adx_period.value)

        dataframe['rsi'] = ta.RSI(dataframe, timeperiod=self.rsi_period.value)

        macd = ta.MACD(dataframe, fastperiod=self.macd_fast.value,
                        slowperiod=self.macd_slow.value,
                        signalperiod=self.macd_signal.value)
        dataframe['macd'] = macd['macd']
        dataframe['macd_signal'] = macd['macdsignal']
        dataframe['macd_hist'] = macd['macdhist']

        dataframe['atr'] = ta.ATR(dataframe, timeperiod=self.atr_period.value)
        dataframe['volume_ema'] = ta.EMA(dataframe['volume'], timeperiod=20)

        dataframe['ema_f_slope'] = (
            (dataframe['ema_f'] - dataframe['ema_f'].shift(3))
            / dataframe['ema_f'].shift(3) * 100
        )

        bb = ta.BBANDS(dataframe, timeperiod=20)
        dataframe['bb_upper'] = bb['upperband']
        dataframe['bb_lower'] = bb['lowerband']
        dataframe['bb_middle'] = bb['middleband']
        dataframe['bb_width'] = (dataframe['bb_upper'] - dataframe['bb_lower']) / dataframe['bb_middle']

        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # ===== 做多：大趋势向上 + 短期动量 + 成交量 + 波动率 =====
        dataframe.loc[
            (
                # 大趋势过滤：价格在100EMA上方
                (dataframe['close'] > dataframe['ema_100']) &
                # 趋势强度
                (dataframe['adx'] > self.adx_threshold.value) &
                (dataframe['plus_di'] > dataframe['minus_di']) &
                # EMA多头排列
                (dataframe['ema_f'] > dataframe['ema_m']) &
                (dataframe['ema_m'] > dataframe['ema_s']) &
                # MACD向上
                (dataframe['macd'] > dataframe['macd_signal']) &
                (dataframe['macd_hist'] > 0) &
                # RSI不超买
                (dataframe['rsi'] > 40) &
                (dataframe['rsi'] < self.rsi_long_max.value) &
                # 价格在EMA快线上方 + 阳线
                (dataframe['close'] > dataframe['ema_f']) &
                (dataframe['ema_f_slope'] > 0) &
                (dataframe['close'] > dataframe['open']) &
                # 成交量确认
                (dataframe['volume'] > dataframe['volume_ema'] * self.volume_factor.value) &
                # 波动率足够
                (dataframe['bb_width'] > dataframe['bb_width'].rolling(50).median())
            ),
            'enter_long'] = 1

        # ===== 做空：大趋势向下 + 短期动量 + 成交量 + 波动率 =====
        dataframe.loc[
            (
                (dataframe['close'] < dataframe['ema_100']) &
                (dataframe['adx'] > self.adx_threshold.value) &
                (dataframe['minus_di'] > dataframe['plus_di']) &
                (dataframe['ema_f'] < dataframe['ema_m']) &
                (dataframe['ema_m'] < dataframe['ema_s']) &
                (dataframe['macd'] < dataframe['macd_signal']) &
                (dataframe['macd_hist'] < 0) &
                (dataframe['rsi'] > self.rsi_short_min.value) &
                (dataframe['rsi'] < 60) &
                (dataframe['close'] < dataframe['ema_f']) &
                (dataframe['ema_f_slope'] < 0) &
                (dataframe['close'] < dataframe['open']) &
                (dataframe['volume'] > dataframe['volume_ema'] * self.volume_factor.value) &
                (dataframe['bb_width'] > dataframe['bb_width'].rolling(50).median())
            ),
            'enter_short'] = 1

        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # 做多退出：AND组合（避免单一假信号退出）
        # MACD死叉 AND (RSI超买 OR 碰布林上轨)
        dataframe.loc[
            (
                (dataframe['macd'] < dataframe['macd_signal']) &
                (dataframe['macd_hist'] < 0) &
                (
                    (dataframe['rsi'] > self.exit_rsi_long.value) |
                    (dataframe['close'] > dataframe['bb_upper'])
                )
            ),
            'exit_long'] = 1

        # 做空退出：AND组合
        dataframe.loc[
            (
                (dataframe['macd'] > dataframe['macd_signal']) &
                (dataframe['macd_hist'] > 0) &
                (
                    (dataframe['rsi'] < self.exit_rsi_short.value) |
                    (dataframe['close'] < dataframe['bb_lower'])
                )
            ),
            'exit_short'] = 1

        return dataframe

    def leverage(self, pair: str, current_time, current_rate: float,
                 proposed_leverage: float, max_leverage: float,
                 entry_tag: str | None, side: str, **kwargs) -> float:
        return self.leverage_num

    def custom_stoploss(self, pair: str, trade: Trade, current_time,
                        current_rate: float, current_profit: float,
                        after_fill: bool, **kwargs) -> float | None:
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if len(dataframe) < 1:
            return None

        last_candle = dataframe.iloc[-1].squeeze()
        atr = last_candle['atr']

        if atr and atr > 0:
            # 2倍ATR止损，最大3%
            dynamic_sl = min((atr * 2.0) / current_rate, 0.03)
            # 盈利后阶梯收紧
            if current_profit > 0.03:
                dynamic_sl = min(dynamic_sl, 0.015)
            if current_profit > 0.05:
                dynamic_sl = min(dynamic_sl, 0.008)
            return min(dynamic_sl, self.stoploss)

        return None

    def custom_exit(self, pair: str, trade: Trade, current_time: datetime,
                    current_profit: float, **kwargs) -> str | None:
        # 盈利3%锁利（匹配5倍杠杆）
        if current_profit >= 0.03 and current_profit < trade.max_rate:
            return 'lock_profit'

        # 盈利6%强制止盈
        if current_profit >= 0.06:
            return 'take_profit_6'

        # 亏损超过2%且趋势减弱，提前止损
        if current_profit <= -0.02:
            dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
            if len(dataframe) > 1:
                adx = dataframe.iloc[-1].squeeze()['adx']
                if adx < 18:
                    return 'trend_weak_cut'

        return None
