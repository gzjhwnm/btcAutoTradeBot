"""
BTC高盈亏比策略 V3 - 1H趋势跟踪
核心：少交易、抓大波段、宽止损+阶梯止盈
V3改动：
  - 提高ADX门槛到25，过滤震荡市（2月震荡18笔亏79U → 减少无效交易）
  - 止损从2.5%放宽到3.5%（ATR动态），减少入场即止损
  - trailing从4%→6%启动，追踪从2.5%→2%，让利润奔跑
  - 加入成交量确认，避免缩量假突破
  - 加入波动率过滤(布林带宽度)，低波动不做
  - 阶梯止盈：5%锁利，10%收紧，15%强止
  - 做多做空加入大周期RSI偏向过滤
目标：profit_factor > 1.5, 胜率 > 45%, 回撤 < 15%
"""

from datetime import datetime
from freqtrade.strategy import IStrategy, IntParameter, DecimalParameter
from freqtrade.persistence import Trade
from pandas import DataFrame
import talib.abstract as ta


class BtcHighRewardRisk(IStrategy):
    INTERFACE_VERSION = 3
    timeframe = '1h'
    can_short = True

    max_open_trades = 2

    # 宽止损 3.5%，给足空间避免假突破扫损
    stoploss = -0.035

    # 无ROI硬止盈
    minimal_roi = {
        "0": 100,
    }

    # trailing: 盈利6%启动，追踪2%（让利润奔跑更久）
    trailing_stop = True
    trailing_stop_positive = 0.02
    trailing_stop_positive_offset = 0.06
    trailing_only_offset_is_reached = True

    use_exit_signal = True
    exit_profit_only = False
    exit_profit_offset = 0.005

    startup_candle_count = 200

    # 5倍杠杆
    leverage_num = IntParameter(3, 7, default=5, space="buy", optimize=True)

    # EMA
    ema_fast = IntParameter(5, 20, default=8, space="buy", optimize=False)
    ema_slow = IntParameter(30, 80, default=40, space="buy", optimize=False)

    # ADX - 提高到25，严格过滤趋势（原20在震荡市产生大量假信号）
    adx_period = IntParameter(12, 21, default=14, space="buy", optimize=True)
    adx_threshold = IntParameter(20, 35, default=25, space="buy", optimize=False)

    # RSI
    rsi_period = IntParameter(10, 21, default=15, space="buy", optimize=False)
    rsi_long_max = IntParameter(55, 70, default=62, space="buy", optimize=False)
    rsi_short_min = IntParameter(30, 45, default=38, space="sell", optimize=False)

    # MACD
    macd_fast = IntParameter(8, 14, default=12, space="buy", optimize=False)
    macd_slow = IntParameter(20, 30, default=29, space="buy", optimize=False)
    macd_signal = IntParameter(5, 12, default=11, space="buy", optimize=False)

    # ATR
    atr_period = IntParameter(12, 24, default=14, space="buy", optimize=True)

    # 布林带
    bb_period = IntParameter(18, 25, default=20, space="buy", optimize=True)

    # 成交量倍数（新增：入场需要成交量确认）
    volume_factor = DecimalParameter(0.5, 1.5, default=0.7, decimals=1, space="buy", optimize=False)

    # 退出
    exit_rsi_long = IntParameter(72, 88, default=80, space="sell", optimize=False)
    exit_rsi_short = IntParameter(12, 28, default=20, space="sell", optimize=False)

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # EMA
        dataframe['ema_f'] = ta.EMA(dataframe, timeperiod=self.ema_fast.value)
        dataframe['ema_s'] = ta.EMA(dataframe, timeperiod=self.ema_slow.value)

        # ADX
        dataframe['adx'] = ta.ADX(dataframe, timeperiod=self.adx_period.value)
        dataframe['plus_di'] = ta.PLUS_DI(dataframe, timeperiod=self.adx_period.value)
        dataframe['minus_di'] = ta.MINUS_DI(dataframe, timeperiod=self.adx_period.value)

        # RSI
        dataframe['rsi'] = ta.RSI(dataframe, timeperiod=self.rsi_period.value)
        # 大周期RSI过滤（50周期，判断多空偏向）
        dataframe['rsi_50'] = ta.RSI(dataframe, timeperiod=50)

        # MACD
        macd = ta.MACD(dataframe, fastperiod=self.macd_fast.value,
                        slowperiod=self.macd_slow.value,
                        signalperiod=self.macd_signal.value)
        dataframe['macd'] = macd['macd']
        dataframe['macd_signal'] = macd['macdsignal']
        dataframe['macd_hist'] = macd['macdhist']

        # ATR
        dataframe['atr'] = ta.ATR(dataframe, timeperiod=self.atr_period.value)

        # 布林带
        bollinger = ta.BBANDS(dataframe, timeperiod=self.bb_period.value)
        dataframe['bb_upper'] = bollinger['upperband']
        dataframe['bb_lower'] = bollinger['lowerband']
        dataframe['bb_middle'] = bollinger['middleband']
        # 布林带宽度（波动率指标）
        dataframe['bb_width'] = (dataframe['bb_upper'] - dataframe['bb_lower']) / dataframe['bb_middle']

        # 成交量
        dataframe['volume_ema'] = ta.EMA(dataframe['volume'], timeperiod=20)

        # EMA斜率
        dataframe['ema_f_slope'] = (
            (dataframe['ema_f'] - dataframe['ema_f'].shift(3))
            / dataframe['ema_f'].shift(3) * 100
        )

        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:

        # 做多：强趋势 + MACD确认 + RSI有空间 + 成交量确认 + 波动率足够
        dataframe.loc[
            (
                # 趋势向上（提高ADX门槛）
                (dataframe['adx'] > self.adx_threshold.value) &
                (dataframe['plus_di'] > dataframe['minus_di']) &
                (dataframe['ema_f'] > dataframe['ema_s']) &
                (dataframe['ema_f_slope'] > 0) &
                # MACD向上
                (dataframe['macd'] > dataframe['macd_signal']) &
                (dataframe['macd_hist'] > 0) &
                # RSI不超买，大周期RSI不超买
                (dataframe['rsi'] > 45) &
                (dataframe['rsi'] < self.rsi_long_max.value) &
                (dataframe['rsi_50'] < 65) &
                # 价格在EMA快线上方
                (dataframe['close'] > dataframe['ema_f']) &
                # 阳线确认
                (dataframe['close'] > dataframe['open']) &
                # 成交量确认（不低于均量的70%）
                (dataframe['volume'] > dataframe['volume_ema'] * self.volume_factor.value) &
                # 波动率足够（布林带宽度 > 中位数，避免低波动横盘）
                (dataframe['bb_width'] > dataframe['bb_width'].rolling(50).median())
            ),
            'enter_long'] = 1

        # 做空：强趋势 + MACD确认 + RSI有空间 + 成交量确认 + 波动率足够
        dataframe.loc[
            (
                (dataframe['adx'] > self.adx_threshold.value) &
                (dataframe['minus_di'] > dataframe['plus_di']) &
                (dataframe['ema_f'] < dataframe['ema_s']) &
                (dataframe['ema_f_slope'] < 0) &
                (dataframe['macd'] < dataframe['macd_signal']) &
                (dataframe['macd_hist'] < 0) &
                (dataframe['rsi'] > self.rsi_short_min.value) &
                (dataframe['rsi'] < 55) &
                (dataframe['rsi_50'] > 35) &
                (dataframe['close'] < dataframe['ema_f']) &
                (dataframe['close'] < dataframe['open']) &
                (dataframe['volume'] > dataframe['volume_ema'] * self.volume_factor.value) &
                (dataframe['bb_width'] > dataframe['bb_width'].rolling(50).median())
            ),
            'enter_short'] = 1

        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # 做多退出
        dataframe.loc[
            (
                (dataframe['macd'] < dataframe['macd_signal']) &
                (dataframe['rsi'] > self.exit_rsi_long.value) &
                (dataframe['ema_f_slope'] <= 0)
            ),
            'exit_long'] = 1

        # 做空退出
        dataframe.loc[
            (
                (dataframe['macd'] > dataframe['macd_signal']) &
                (dataframe['rsi'] < self.exit_rsi_short.value) &
                (dataframe['ema_f_slope'] >= 0)
            ),
            'exit_short'] = 1

        return dataframe

    def leverage(self, pair, current_time, current_rate, proposed_leverage,
                 max_leverage, entry_tag, side, **kwargs) -> float:
        return self.leverage_num.value

    def custom_stoploss(self, pair, trade, current_time, current_rate,
                        current_profit, after_fill, **kwargs) -> float | None:
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if len(dataframe) < 1:
            return None

        atr = dataframe.iloc[-1]['atr']
        if atr and atr > 0:
            # 2倍ATR止损，最大3.5%（原1.5倍太紧，2倍给更多空间）
            sl = min((atr * 2.0) / current_rate, 0.035)
            # 盈利后阶梯收紧
            if current_profit > 0.06:
                sl = min(sl, 0.02)   # 6%后止损收到2%
            if current_profit > 0.10:
                sl = min(sl, 0.012)  # 10%后止损收到1.2%
            return sl
        return None

    def custom_exit(self, pair, trade, current_time, current_rate,
                    current_profit, **kwargs) -> str | None:
        # 阶梯止盈：5%锁利（原逻辑但提高门槛）
        if current_profit >= 0.05 and current_profit < trade.max_rate:
            return 'lock_profit'
        # 15%强制止盈
        if current_profit >= 0.15:
            return 'take_profit_15'
        return None
