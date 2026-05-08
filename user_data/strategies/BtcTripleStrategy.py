"""
BTC永续合约 V3 - 三仓位组合策略
- 短线仓位(33%): 快进快出，EMA9/21 + RSI，1%止盈0.5%止损
- 趋势仓位(33%): 趋势跟踪，EMA18/89 + MACD，宽止盈宽止损
- 底仓仓位(34%): 持有为主，EMA50/200判断大方向，低买高卖
"""

from datetime import datetime
from freqtrade.strategy import IStrategy, IntParameter, DecimalParameter
from freqtrade.persistence import Trade
from pandas import DataFrame
import talib.abstract as ta


class BtcTripleStrategy(IStrategy):
    INTERFACE_VERSION = 3
    timeframe = '15m'
    can_short = True

    # 每次只开1笔，由entry_tag区分仓位类型
    # 实际通过stake_amount控制各1/3
    max_open_trades = 3

    # 通用止损（短线在custom_stoploss里覆盖）
    stoploss = -0.08

    # 不用ROI，全靠信号退出
    minimal_roi = {
        "0": 100,  # 基本不触发ROI
    }

    # 移动止损（趋势仓位用）
    trailing_stop = True
    trailing_stop_positive = 0.02
    trailing_stop_positive_offset = 0.04
    trailing_only_offset_is_reached = True

    use_exit_signal = True
    exit_profit_only = False
    exit_profit_offset = 0.005

    startup_candle_count = 200

    # ===== 短线参数 =====
    scalping_ema_fast = IntParameter(5, 15, default=9, space="buy", optimize=True)
    scalping_ema_slow = IntParameter(15, 30, default=21, space="buy", optimize=True)
    scalping_rsi_period = IntParameter(7, 21, default=10, space="buy", optimize=True)
    scalping_rsi_buy = IntParameter(20, 45, default=30, space="buy", optimize=True)
    scalping_rsi_sell = IntParameter(55, 80, default=70, space="sell", optimize=True)

    # ===== 趋势参数 =====
    trend_ema_fast = IntParameter(15, 30, default=18, space="buy", optimize=True)
    trend_ema_slow = IntParameter(60, 120, default=89, space="buy", optimize=True)
    trend_macd_fast = IntParameter(8, 15, default=13, space="buy", optimize=True)
    trend_macd_slow = IntParameter(20, 40, default=30, space="buy", optimize=True)
    trend_macd_signal = IntParameter(5, 12, default=7, space="buy", optimize=True)
    trend_rsi_period = IntParameter(10, 25, default=17, space="buy", optimize=True)

    # ===== 底仓参数 =====
    base_ema_mid = IntParameter(40, 80, default=50, space="buy", optimize=True)
    base_ema_slow = IntParameter(150, 250, default=200, space="buy", optimize=True)
    base_rsi_period = IntParameter(14, 30, default=21, space="buy", optimize=True)
    base_rsi_oversold = IntParameter(20, 40, default=30, space="buy", optimize=True)
    base_rsi_overbought = IntParameter(60, 85, default=75, space="sell", optimize=True)
    base_bb_period = IntParameter(15, 30, default=20, space="buy", optimize=True)

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # === 短线指标 ===
        dataframe['scalp_ema_fast'] = ta.EMA(dataframe, timeperiod=self.scalping_ema_fast.value)
        dataframe['scalp_ema_slow'] = ta.EMA(dataframe, timeperiod=self.scalping_ema_slow.value)
        dataframe['scalp_rsi'] = ta.RSI(dataframe, timeperiod=self.scalping_rsi_period.value)

        # === 趋势指标 ===
        dataframe['trend_ema_fast'] = ta.EMA(dataframe, timeperiod=self.trend_ema_fast.value)
        dataframe['trend_ema_slow'] = ta.EMA(dataframe, timeperiod=self.trend_ema_slow.value)
        macd = ta.MACD(dataframe, fastperiod=self.trend_macd_fast.value,
                        slowperiod=self.trend_macd_slow.value,
                        signalperiod=self.trend_macd_signal.value)
        dataframe['trend_macd'] = macd['macd']
        dataframe['trend_macd_signal'] = macd['macdsignal']
        dataframe['trend_macd_hist'] = macd['macdhist']
        dataframe['trend_rsi'] = ta.RSI(dataframe, timeperiod=self.trend_rsi_period.value)

        # 趋势强度
        dataframe['trend_ema_fast_slope'] = (
            (dataframe['trend_ema_fast'] - dataframe['trend_ema_fast'].shift(5))
            / dataframe['trend_ema_fast'].shift(5) * 100
        )

        # === 底仓指标 ===
        dataframe['base_ema_mid'] = ta.EMA(dataframe, timeperiod=self.base_ema_mid.value)
        dataframe['base_ema_slow'] = ta.EMA(dataframe, timeperiod=self.base_ema_slow.value)
        dataframe['base_rsi'] = ta.RSI(dataframe, timeperiod=self.base_rsi_period.value)
        bb = ta.BBANDS(dataframe, timeperiod=self.base_bb_period.value)
        dataframe['base_bb_upper'] = bb['upperband']
        dataframe['base_bb_middle'] = bb['middleband']
        dataframe['base_bb_lower'] = bb['lowerband']
        dataframe['base_bb_width'] = (
            (dataframe['base_bb_upper'] - dataframe['base_bb_lower']) / dataframe['base_bb_middle']
        )

        # 通用指标
        dataframe['atr'] = ta.ATR(dataframe, timeperiod=14)
        dataframe['volume_ema'] = ta.EMA(dataframe['volume'], timeperiod=20)

        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:

        # ===== 短线做多：EMA金叉 + RSI回升 =====
        scalp_long = (
            (dataframe['scalp_ema_fast'] > dataframe['scalp_ema_slow']) &
            (dataframe['scalp_ema_fast'].shift(1) <= dataframe['scalp_ema_slow'].shift(1)) &  # 刚金叉
            (dataframe['scalp_rsi'] > self.scalping_rsi_buy.value) &
            (dataframe['scalp_rsi'] < 55) &
            (dataframe['close'] > dataframe['scalp_ema_fast']) &
            (dataframe['volume'] > dataframe['volume_ema'] * 0.8)
        )
        dataframe.loc[scalp_long, 'enter_long'] = 1
        dataframe.loc[scalp_long, 'enter_tag'] = 'scalp_long'

        # ===== 短线做空：EMA死叉 + RSI回落 =====
        scalp_short = (
            (dataframe['scalp_ema_fast'] < dataframe['scalp_ema_slow']) &
            (dataframe['scalp_ema_fast'].shift(1) >= dataframe['scalp_ema_slow'].shift(1)) &  # 刚死叉
            (dataframe['scalp_rsi'] < 100 - self.scalping_rsi_buy.value) &
            (dataframe['scalp_rsi'] > 45) &
            (dataframe['close'] < dataframe['scalp_ema_fast']) &
            (dataframe['volume'] > dataframe['volume_ema'] * 0.8)
        )
        dataframe.loc[scalp_short, 'enter_short'] = 1
        dataframe.loc[scalp_short, 'enter_tag'] = 'scalp_short'

        # ===== 趋势做多：EMA多头排列 + MACD向上 + 趋势加速 =====
        trend_long = (
            (dataframe['trend_ema_fast'] > dataframe['trend_ema_slow']) &
            (dataframe['trend_macd'] > dataframe['trend_macd_signal']) &
            (dataframe['trend_macd_hist'] > 0) &
            (dataframe['trend_ema_fast_slope'] > 0) &
            (dataframe['trend_rsi'] > 35) &
            (dataframe['trend_rsi'] < 65) &
            (dataframe['close'] > dataframe['trend_ema_fast']) &
            (dataframe['volume'] > dataframe['volume_ema'] * 0.5)
        )
        dataframe.loc[trend_long, 'enter_long'] = 1
        dataframe.loc[trend_long, 'enter_tag'] = 'trend_long'

        # ===== 趋势做空：EMA空头排列 + MACD向下 =====
        trend_short = (
            (dataframe['trend_ema_fast'] < dataframe['trend_ema_slow']) &
            (dataframe['trend_macd'] < dataframe['trend_macd_signal']) &
            (dataframe['trend_macd_hist'] < 0) &
            (dataframe['trend_ema_fast_slope'] < 0) &
            (dataframe['trend_rsi'] > 35) &
            (dataframe['trend_rsi'] < 65) &
            (dataframe['close'] < dataframe['trend_ema_fast']) &
            (dataframe['volume'] > dataframe['volume_ema'] * 0.5)
        )
        dataframe.loc[trend_short, 'enter_short'] = 1
        dataframe.loc[trend_short, 'enter_tag'] = 'trend_short'

        # ===== 底仓做多：价格触及布林下轨 + RSI超卖 + 大趋势向上 =====
        base_long = (
            (dataframe['base_ema_mid'] > dataframe['base_ema_slow']) &  # 大趋势向上
            (dataframe['close'] <= dataframe['base_bb_lower']) &  # 触及下轨
            (dataframe['base_rsi'] < self.base_rsi_oversold.value) &  # RSI超卖
            (dataframe['base_bb_width'] > 0.02)  # 布林带有宽度（非极窄）
        )
        dataframe.loc[base_long, 'enter_long'] = 1
        dataframe.loc[base_long, 'enter_tag'] = 'base_long'

        # ===== 底仓做空：价格触及布林上轨 + RSI超买 + 大趋势向下 =====
        base_short = (
            (dataframe['base_ema_mid'] < dataframe['base_ema_slow']) &  # 大趋势向下
            (dataframe['close'] >= dataframe['base_bb_upper']) &  # 触及上轨
            (dataframe['base_rsi'] > self.base_rsi_overbought.value) &  # RSI超买
            (dataframe['base_bb_width'] > 0.02)
        )
        dataframe.loc[base_short, 'enter_short'] = 1
        dataframe.loc[base_short, 'enter_tag'] = 'base_short'

        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:

        # 短线退出：反向信号或RSI极端
        scalp_exit_long = (
            (dataframe['scalp_ema_fast'] < dataframe['scalp_ema_slow']) |
            (dataframe['scalp_rsi'] > self.scalping_rsi_sell.value)
        )
        dataframe.loc[scalp_exit_long, 'exit_long'] = 1
        dataframe.loc[scalp_exit_long, 'exit_tag'] = 'scalp_exit'

        scalp_exit_short = (
            (dataframe['scalp_ema_fast'] > dataframe['scalp_ema_slow']) |
            (dataframe['scalp_rsi'] < (100 - self.scalping_rsi_sell.value))
        )
        dataframe.loc[scalp_exit_short, 'exit_short'] = 1
        dataframe.loc[scalp_exit_short, 'exit_tag'] = 'scalp_exit'

        # 趋势退出：MACD死叉
        trend_exit_long = (
            (dataframe['trend_macd'] < dataframe['trend_macd_signal']) &
            (dataframe['trend_macd_hist'] < 0) &
            (dataframe['trend_rsi'] > 65)
        )
        dataframe.loc[trend_exit_long, 'exit_long'] = 1
        dataframe.loc[trend_exit_long, 'exit_tag'] = 'trend_exit'

        trend_exit_short = (
            (dataframe['trend_macd'] > dataframe['trend_macd_signal']) &
            (dataframe['trend_macd_hist'] > 0) &
            (dataframe['trend_rsi'] < 35)
        )
        dataframe.loc[trend_exit_short, 'exit_short'] = 1
        dataframe.loc[trend_exit_short, 'exit_tag'] = 'trend_exit'

        # 底仓退出：回到布林中轨
        base_exit_long = (
            (dataframe['close'] >= dataframe['base_bb_middle'])
        )
        dataframe.loc[base_exit_long, 'exit_long'] = 1
        dataframe.loc[base_exit_long, 'exit_tag'] = 'base_exit'

        base_exit_short = (
            (dataframe['close'] <= dataframe['base_bb_middle'])
        )
        dataframe.loc[base_exit_short, 'exit_short'] = 1
        dataframe.loc[base_exit_short, 'exit_tag'] = 'base_exit'

        return dataframe

    def custom_stake_amount(self, pair: str, current_time, current_rate: float,
                            proposed_stake: float, min_stake: float | None,
                            max_stake: float, leverage: float,
                            entry_tag: str | None, side: str, **kwargs) -> float:
        """按仓位类型分配资金：各占1/3"""
        if entry_tag and entry_tag.startswith('scalp'):
            return proposed_stake * 0.33
        elif entry_tag and entry_tag.startswith('trend'):
            return proposed_stake * 0.33
        elif entry_tag and entry_tag.startswith('base'):
            return proposed_stake * 0.34
        return proposed_stake

    def leverage(self, pair: str, current_time, current_rate: float,
                 proposed_leverage: float, max_leverage: float,
                 entry_tag: str | None, side: str, **kwargs) -> float:
        """短线3倍，趋势4倍，底仓2倍"""
        if entry_tag and entry_tag.startswith('scalp'):
            return 3
        elif entry_tag and entry_tag.startswith('trend'):
            return 4
        elif entry_tag and entry_tag.startswith('base'):
            return 2
        return 3

    def custom_stoploss(self, pair: str, trade: Trade, current_time,
                        current_rate: float, current_profit: float,
                        after_fill: bool, **kwargs) -> float | None:
        """不同仓位不同止损"""
        tag = trade.enter_tag if trade.enter_tag else ''

        if tag.startswith('scalp'):
            # 短线： tight stop 1.5%
            return -0.015
        elif tag.startswith('trend'):
            # 趋势：ATR动态止损
            dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
            if len(dataframe) > 1:
                atr = dataframe.iloc[-1].squeeze()['atr']
                if atr and atr > 0:
                    return min((atr * 2.0) / current_rate, 0.06)
            return -0.05
        elif tag.startswith('base'):
            # 底仓：宽止损3%
            return -0.03

        return None

    def custom_exit(self, pair: str, trade: Trade, current_time: datetime,
                    current_rate: float, current_profit: float, **kwargs) -> str | None:
        """短线仓位微利就走"""
        tag = trade.enter_tag if trade.enter_tag else ''

        if tag.startswith('scalp'):
            if current_profit >= 0.012:  # 1.2%止盈
                return 'scalp_take_profit'
            if current_profit <= -0.01:  # 1%止损
                return 'scalp_stop'

        elif tag.startswith('trend'):
            if current_profit >= 0.08:  # 8%止盈
                return 'trend_take_profit'

        elif tag.startswith('base'):
            if current_profit >= 0.05:  # 5%止盈
                return 'base_take_profit'

        return None

