"""
BTC永续合约策略 - 基于EMA趋势跟踪 + RSI过滤
适合BTC/USDT 永续合约，15分钟K线
"""

from freqtrade.strategy import IStrategy, DecimalParameter, IntParameter
from freqtrade.persistence import Trade
from pandas import DataFrame
import talib.abstract as ta


class BtcFuturesStrategy(IStrategy):
    # 策略元信息
    INTERFACE_VERSION = 3

    # 时间框架
    timeframe = '15m'

    # 是否可以做空（合约模式）
    can_short = True

    # ROI - 利润目标（可后续优化）
    minimal_roi = {
        "0": 0.05,    # 5%止盈
        "30": 0.03,   # 30分钟后3%止盈
        "60": 0.02,   # 60分钟后2%止盈
        "120": 0.01,  # 120分钟后1%止盈
    }

    # 止损
    stoploss = -0.03  # 3%止损

    # 移动止损
    trailing_stop = True
    trailing_stop_positive = 0.01      # 盈利1%后启用移动止损
    trailing_stop_positive_offset = 0.02  # 盈利2%才开始追踪
    trailing_only_offset_is_reached = True

    # 同时持有交易数
    max_open_trades = 3

    # 杠杆倍数
    leverage_num = IntParameter(1, 20, default=5, space="buy", optimize=True)

    # EMA参数
    ema_fast = IntParameter(5, 20, default=8, space="buy", optimize=True)
    ema_medium = IntParameter(20, 50, default=21, space="buy", optimize=True)
    ema_slow = IntParameter(50, 200, default=55, space="buy", optimize=True)

    # RSI参数
    rsi_period = IntParameter(10, 30, default=14, space="buy", optimize=True)
    rsi_buy = IntParameter(20, 40, default=30, space="buy", optimize=True)
    rsi_sell = IntParameter(60, 80, default=70, space="sell", optimize=True)

    # ATR参数（用于动态止损）
    atr_period = IntParameter(10, 30, default=14, space="buy", optimize=True)

    # 使用ROI还是自定义退出
    use_exit_signal = True
    exit_profit_only = False
    exit_profit_offset = 0.01
    ignore_roi_if_entry_signal = False

    # 指标计算
    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # EMA
        dataframe['ema_fast'] = ta.EMA(dataframe, timeperiod=self.ema_fast.value)
        dataframe['ema_medium'] = ta.EMA(dataframe, timeperiod=self.ema_medium.value)
        dataframe['ema_slow'] = ta.EMA(dataframe, timeperiod=self.ema_slow.value)

        # RSI
        dataframe['rsi'] = ta.RSI(dataframe, timeperiod=self.rsi_period.value)

        # ATR
        dataframe['atr'] = ta.ATR(dataframe, timeperiod=self.atr_period.value)

        # 成交量EMA
        dataframe['volume_ema'] = ta.EMA(dataframe['volume'], timeperiod=20)

        # 布林带
        bollinger = ta.BBANDS(dataframe, timeperiod=20)
        dataframe['bb_upper'] = bollinger['upperband']
        dataframe['bb_middle'] = bollinger['middleband']
        dataframe['bb_lower'] = bollinger['lowerband']
        dataframe['bb_width'] = (dataframe['bb_upper'] - dataframe['bb_lower']) / dataframe['bb_middle']

        return dataframe

    # 做多入场信号
    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe.loc[
            (
                # EMA趋势向上：快速EMA > 中速EMA > 慢速EMA
                (dataframe['ema_fast'] > dataframe['ema_medium']) &
                (dataframe['ema_medium'] > dataframe['ema_slow']) &
                # RSI超卖回升或中性偏强
                (dataframe['rsi'] > self.rsi_buy.value) &
                (dataframe['rsi'] < 60) &
                # 收盘价在快速EMA上方
                (dataframe['close'] > dataframe['ema_fast']) &
                # 成交量放大
                (dataframe['volume'] > dataframe['volume_ema'] * 0.8) &
                # 确保之前没有连续下跌
                (dataframe['close'] > dataframe['open'])
            ),
            'enter_long'] = 1

        return dataframe

    # 做空入场信号
    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # 先调用父类做多逻辑（避免覆盖）
        dataframe = super().populate_entry_trend(dataframe, metadata)

        dataframe.loc[
            (
                # EMA趋势向下：快速EMA < 中速EMA < 慢速EMA
                (dataframe['ema_fast'] < dataframe['ema_medium']) &
                (dataframe['ema_medium'] < dataframe['ema_slow']) &
                # RSI超买回落
                (dataframe['rsi'] < self.rsi_sell.value) &
                (dataframe['rsi'] > 40) &
                # 收盘价在快速EMA下方
                (dataframe['close'] < dataframe['ema_fast']) &
                # 成交量放大
                (dataframe['volume'] > dataframe['volume_ema'] * 0.8) &
                # 阴线
                (dataframe['close'] < dataframe['open'])
            ),
            'enter_short'] = 1

        return dataframe

    # 做多退出信号
    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe.loc[
            (
                # 快速EMA下穿中速EMA
                (dataframe['ema_fast'] < dataframe['ema_medium']) &
                # RSI超买
                (dataframe['rsi'] > self.rsi_sell.value)
            ),
            'exit_long'] = 1

        return dataframe

    # 做空退出信号
    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe = super().populate_exit_trend(dataframe, metadata)

        dataframe.loc[
            (
                # 快速EMA上穿中速EMA
                (dataframe['ema_fast'] > dataframe['ema_medium']) &
                # RSI超卖
                (dataframe['rsi'] < self.rsi_buy.value)
            ),
            'exit_short'] = 1

        return dataframe

    # 设置杠杆
    def leverage(self, pair: str, current_time, current_rate: float,
                 proposed_leverage: float, max_leverage: float,
                 entry_tag: str | None, side: str, **kwargs) -> float:
        return self.leverage_num.value

    # 自定义止损（基于ATR）
    def custom_stoploss(self, pair: str, trade: Trade, current_time,
                        current_rate: float, current_profit: float,
                        after_fill: bool, **kwargs) -> float | None:
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if len(dataframe) < 1:
            return None

        last_candle = dataframe.iloc[-1].squeeze()
        atr = last_candle['atr']

        if atr and atr > 0:
            # 动态止损：1.5倍ATR
            dynamic_sl = (atr * 1.5) / current_rate

            # 确保止损不超过最大止损
            return min(dynamic_sl, self.stoploss)

        return None
