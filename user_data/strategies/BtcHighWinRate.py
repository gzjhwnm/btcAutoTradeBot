"""
BTC高胜率策略 V4 - 宁可错过，不可做错
核心：多重指标共振 + ADX趋势过滤 + 只做顺势
目标胜率：70%+
"""

from datetime import datetime
from freqtrade.strategy import IStrategy, IntParameter, DecimalParameter
from freqtrade.persistence import Trade
from pandas import DataFrame
import talib.abstract as ta


class BtcHighWinRate(IStrategy):
    INTERFACE_VERSION = 3
    timeframe = '15m'
    can_short = True

    max_open_trades = 2

    # 宽止损 + 宽止盈，让利润奔跑
    stoploss = -0.04  # 4%止损
    minimal_roi = {
        "0": 100,  # 不用ROI退出
    }

    # 移动止损：盈利2%后启用，追踪1.5%
    trailing_stop = True
    trailing_stop_positive = 0.015
    trailing_stop_positive_offset = 0.02
    trailing_only_offset_is_reached = True

    use_exit_signal = True
    exit_profit_only = False
    exit_profit_offset = 0.005

    startup_candle_count = 200

    # 3倍杠杆
    leverage_num = 3

    # ===== 参数 =====
    # EMA
    ema_fast = IntParameter(10, 25, default=12, space="buy", optimize=True)
    ema_mid = IntParameter(25, 60, default=26, space="buy", optimize=True)
    ema_slow = IntParameter(60, 120, default=60, space="buy", optimize=True)

    # ADX（趋势强度过滤，关键！）
    adx_period = IntParameter(10, 25, default=14, space="buy", optimize=True)
    adx_threshold = IntParameter(18, 35, default=22, space="buy", optimize=True)

    # RSI
    rsi_period = IntParameter(10, 21, default=14, space="buy", optimize=True)
    rsi_long_max = IntParameter(45, 60, default=55, space="buy", optimize=True)
    rsi_short_min = IntParameter(40, 55, default=45, space="sell", optimize=True)

    # MACD
    macd_fast = IntParameter(8, 14, default=12, space="buy", optimize=True)
    macd_slow = IntParameter(20, 30, default=26, space="buy", optimize=True)
    macd_signal = IntParameter(5, 12, default=9, space="buy", optimize=True)

    # ATR（动态止损参考）
    atr_period = IntParameter(10, 21, default=14, space="buy", optimize=True)

    # 成交量过滤
    volume_factor = DecimalParameter(0.5, 1.5, default=0.8, decimals=1, space="buy", optimize=True)

    # 退出RSI
    exit_rsi_long = IntParameter(65, 85, default=75, space="sell", optimize=True)
    exit_rsi_short = IntParameter(15, 35, default=25, space="sell", optimize=True)

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # EMA三线
        dataframe['ema_f'] = ta.EMA(dataframe, timeperiod=self.ema_fast.value)
        dataframe['ema_m'] = ta.EMA(dataframe, timeperiod=self.ema_mid.value)
        dataframe['ema_s'] = ta.EMA(dataframe, timeperiod=self.ema_slow.value)

        # ADX - 趋势强度
        dataframe['adx'] = ta.ADX(dataframe, timeperiod=self.adx_period.value)
        dataframe['plus_di'] = ta.PLUS_DI(dataframe, timeperiod=self.adx_period.value)
        dataframe['minus_di'] = ta.MINUS_DI(dataframe, timeperiod=self.adx_period.value)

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

        # EMA斜率
        dataframe['ema_f_slope'] = (
            (dataframe['ema_f'] - dataframe['ema_f'].shift(3))
            / dataframe['ema_f'].shift(3) * 100
        )

        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:

        # ===== 做多：5重确认 =====
        # 1. ADX > 阈值（有趋势）
        # 2. EMA排列：f > m > s（多头）
        # 3. MACD金叉（macd > signal，hist > 0）
        # 4. RSI不超买（有上涨空间）
        # 5. 成交量放大
        # 额外：+DI > -DI（多头力量强）
        dataframe.loc[
            (
                # 1. 趋势存在
                (dataframe['adx'] > self.adx_threshold.value) &
                (dataframe['plus_di'] > dataframe['minus_di']) &
                # 2. EMA多头排列
                (dataframe['ema_f'] > dataframe['ema_m']) &
                (dataframe['ema_m'] > dataframe['ema_s']) &
                # 3. MACD向上
                (dataframe['macd'] > dataframe['macd_signal']) &
                (dataframe['macd_hist'] > 0) &
                # 4. RSI有空间
                (dataframe['rsi'] > 40) &
                (dataframe['rsi'] < self.rsi_long_max.value) &
                # 5. 成交量
                (dataframe['volume'] > dataframe['volume_ema'] * self.volume_factor.value) &
                # 6. 价格在快线上方
                (dataframe['close'] > dataframe['ema_f']) &
                # 7. 快线斜率为正
                (dataframe['ema_f_slope'] > 0) &
                # 8. 阳线确认
                (dataframe['close'] > dataframe['open'])
            ),
            'enter_long'] = 1

        # ===== 做空：5重确认（镜像） =====
        dataframe.loc[
            (
                # 1. 趋势存在
                (dataframe['adx'] > self.adx_threshold.value) &
                (dataframe['minus_di'] > dataframe['plus_di']) &
                # 2. EMA空头排列
                (dataframe['ema_f'] < dataframe['ema_m']) &
                (dataframe['ema_m'] < dataframe['ema_s']) &
                # 3. MACD向下
                (dataframe['macd'] < dataframe['macd_signal']) &
                (dataframe['macd_hist'] < 0) &
                # 4. RSI有空间
                (dataframe['rsi'] > self.rsi_short_min.value) &
                (dataframe['rsi'] < 60) &
                # 5. 成交量
                (dataframe['volume'] > dataframe['volume_ema'] * self.volume_factor.value) &
                # 6. 价格在快线下方
                (dataframe['close'] < dataframe['ema_f']) &
                # 7. 快线斜率为负
                (dataframe['ema_f_slope'] < 0) &
                # 8. 阴线确认
                (dataframe['close'] < dataframe['open'])
            ),
            'enter_short'] = 1

        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:

        # 做多退出：趋势减弱
        dataframe.loc[
            (
                # MACD死叉
                (dataframe['macd'] < dataframe['macd_signal']) &
                (dataframe['macd_hist'] < 0) &
                # 或RSI超买
                (dataframe['rsi'] > self.exit_rsi_long.value)
            ),
            'exit_long'] = 1

        # 做空退出：趋势减弱
        dataframe.loc[
            (
                # MACD金叉
                (dataframe['macd'] > dataframe['macd_signal']) &
                (dataframe['macd_hist'] > 0) &
                # 或RSI超卖
                (dataframe['rsi'] < self.exit_rsi_short.value)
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
            # 2倍ATR止损，最大6%
            dynamic_sl = min((atr * 2.0) / current_rate, 0.06)
            return min(dynamic_sl, self.stoploss)

        return None

    def custom_exit(self, pair: str, trade: Trade, current_time: datetime,
                    current_rate: float, current_profit: float, **kwargs) -> str | None:
        # 盈利5%以上且开始回撤，锁利
        if current_profit >= 0.05 and current_profit < trade.max_rate:
            return 'lock_profit'

        # 盈利10%强制止盈
        if current_profit >= 0.10:
            return 'take_profit_10'

        return None
