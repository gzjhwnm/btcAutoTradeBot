"""
BTC永续合约策略 V2 - 优化版
- 放宽盈亏比：止损5% / 止盈8-15%
- 多空平衡：优化EMA+RSI入场条件
- 加MACD辅助确认趋势
- 降低杠杆到3倍
"""

from freqtrade.strategy import IStrategy, DecimalParameter, IntParameter
from freqtrade.persistence import Trade
from pandas import DataFrame
import talib.abstract as ta


class BtcFuturesV2(IStrategy):
    INTERFACE_VERSION = 3
    timeframe = '15m'
    can_short = True

    # 盈亏比优化：宽止损 + 高止盈
    minimal_roi = {
        "0": 0.15,      # 15%止盈
        "60": 0.10,     # 60分钟后10%
        "180": 0.06,    # 3小时后6%
        "360": 0.03,    # 6小时后3%
    }

    stoploss = -0.05  # 5%止损

    # 移动止损：盈利3%后启用，追踪1.5%
    trailing_stop = True
    trailing_stop_positive = 0.015
    trailing_stop_positive_offset = 0.03
    trailing_only_offset_is_reached = True

    max_open_trades = 2

    # 3倍杠杆（更安全）
    leverage_num = IntParameter(1, 10, default=3, space="buy", optimize=True)

    # EMA参数
    ema_fast = IntParameter(5, 20, default=9, space="buy", optimize=True)
    ema_slow = IntParameter(30, 100, default=50, space="buy", optimize=True)

    # RSI
    rsi_period = IntParameter(10, 30, default=14, space="buy", optimize=True)
    rsi_buy = IntParameter(25, 45, default=35, space="buy", optimize=True)
    rsi_sell = IntParameter(55, 80, default=65, space="sell", optimize=True)

    # MACD
    macd_fast = IntParameter(8, 15, default=12, space="buy", optimize=True)
    macd_slow = IntParameter(20, 35, default=26, space="buy", optimize=True)
    macd_signal = IntParameter(5, 12, default=9, space="buy", optimize=True)

    # ATR
    atr_period = IntParameter(10, 30, default=14, space="buy", optimize=True)

    use_exit_signal = True
    exit_profit_only = False
    exit_profit_offset = 0.01
    ignore_roi_if_entry_signal = False

    # 需要预热55根K线
    startup_candle_count = 60

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # EMA
        dataframe['ema_fast'] = ta.EMA(dataframe, timeperiod=self.ema_fast.value)
        dataframe['ema_slow'] = ta.EMA(dataframe, timeperiod=self.ema_slow.value)

        # RSI
        dataframe['rsi'] = ta.RSI(dataframe, timeperiod=self.rsi_period.value)

        # MACD
        macd = ta.MACD(dataframe, fastperiod=self.macd_fast.value,
                        slowperiod=self.macd_slow.value,
                        signalperiod=self.macd_signal.value)
        dataframe['macd'] = macd['macd']
        dataframe['macd_signal'] = macd['macdsignal']
        dataframe['macd_hist'] = macd['macdhist']

        # ATR
        dataframe['atr'] = ta.ATR(dataframe, timeperiod=self.atr_period.value)

        # 成交量
        dataframe['volume_ema'] = ta.EMA(dataframe['volume'], timeperiod=20)

        # 布林带
        bollinger = ta.BBANDS(dataframe, timeperiod=20)
        dataframe['bb_upper'] = bollinger['upperband']
        dataframe['bb_middle'] = bollinger['middleband']
        dataframe['bb_lower'] = bollinger['lowerband']

        # EMA斜率（趋势强度）
        dataframe['ema_fast_slope'] = (dataframe['ema_fast'] - dataframe['ema_fast'].shift(5)) / dataframe['ema_fast'].shift(5) * 100
        dataframe['ema_slow_slope'] = (dataframe['ema_slow'] - dataframe['ema_slow'].shift(10)) / dataframe['ema_slow'].shift(10) * 100

        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # 做多：EMA金叉 + MACD向上 + RSI不超买
        dataframe.loc[
            (
                # 趋势向上：快线在慢线上方
                (dataframe['ema_fast'] > dataframe['ema_slow']) &
                # MACD金叉或MACD柱状图为正
                (
                    (dataframe['macd'] > dataframe['macd_signal']) &
                    (dataframe['macd_hist'] > 0)
                ) &
                # RSI：不超买，有上涨空间
                (dataframe['rsi'] > self.rsi_buy.value) &
                (dataframe['rsi'] < 55) &
                # 价格在快线上方（确认趋势）
                (dataframe['close'] > dataframe['ema_fast']) &
                # 快线斜率为正（趋势加速）
                (dataframe['ema_fast_slope'] > 0) &
                # 有成交量
                (dataframe['volume'] > dataframe['volume_ema'] * 0.5)
            ),
            'enter_long'] = 1

        # 做空：EMA死叉 + MACD向下 + RSI不超卖
        dataframe.loc[
            (
                # 趋势向下：快线在慢线下方
                (dataframe['ema_fast'] < dataframe['ema_slow']) &
                # MACD死叉或MACD柱状图为负
                (
                    (dataframe['macd'] < dataframe['macd_signal']) &
                    (dataframe['macd_hist'] < 0)
                ) &
                # RSI：不超卖，有下跌空间
                (dataframe['rsi'] < self.rsi_sell.value) &
                (dataframe['rsi'] > 45) &
                # 价格在快线下方
                (dataframe['close'] < dataframe['ema_fast']) &
                # 快线斜率为负
                (dataframe['ema_fast_slope'] < 0) &
                # 有成交量
                (dataframe['volume'] > dataframe['volume_ema'] * 0.5)
            ),
            'enter_short'] = 1

        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # 做多退出：趋势反转
        dataframe.loc[
            (
                (dataframe['ema_fast'] < dataframe['ema_slow']) &
                (dataframe['macd'] < dataframe['macd_signal']) &
                (dataframe['rsi'] > self.rsi_sell.value)
            ),
            'exit_long'] = 1

        # 做空退出：趋势反转
        dataframe.loc[
            (
                (dataframe['ema_fast'] > dataframe['ema_slow']) &
                (dataframe['macd'] > dataframe['macd_signal']) &
                (dataframe['rsi'] < self.rsi_buy.value)
            ),
            'exit_short'] = 1

        return dataframe

    def leverage(self, pair: str, current_time, current_rate: float,
                 proposed_leverage: float, max_leverage: float,
                 entry_tag: str | None, side: str, **kwargs) -> float:
        return self.leverage_num.value

    def custom_stoploss(self, pair: str, trade: Trade, current_time,
                        current_rate: float, current_profit: float,
                        after_fill: bool, **kwargs) -> float | None:
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if len(dataframe) < 1:
            return None

        last_candle = dataframe.iloc[-1].squeeze()
        atr = last_candle['atr']

        if atr and atr > 0:
            # 2倍ATR动态止损，但不超过7%
            dynamic_sl = min((atr * 2.0) / current_rate, 0.07)
            return min(dynamic_sl, self.stoploss)

        return None
