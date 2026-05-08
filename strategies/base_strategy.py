"""
strategies.base_strategy - 策略基类

定义所有交易策略的通用接口和数据验证逻辑。
每个具体策略必须实现 calculate_indicators, generate_entry_signal, generate_exit_signal。
"""

from abc import ABC, abstractmethod
from typing import Any, Dict

from pandas import DataFrame


class BaseStrategy(ABC):
    """策略基类。

    Attributes:
        name: 策略唯一标识。
        description: 策略描述。
        timeframe: 策略主时间框架。
        can_short: 是否支持做空。
    """

    name: str = 'base'
    description: str = ''
    timeframe: str = '1h'
    can_short: bool = True

    # ------------------------------------------------------------------
    # 抽象方法 —— 子类必须实现
    # ------------------------------------------------------------------

    @abstractmethod
    def calculate_indicators(self, df: DataFrame) -> DataFrame:
        """计算策略需要的指标。

        在 DataFrame 上添加策略所需的指标列，返回增强后的 DataFrame。

        Args:
            df: 包含 OHLCV 列的 DataFrame。

        Returns:
            添加了指标列的 DataFrame。
        """

    @abstractmethod
    def generate_entry_signal(self, df: DataFrame, multi_tf: Dict[str, DataFrame]) -> Dict[str, Any]:
        """生成入场信号。

        Args:
            df: 主时间框架的 K 线数据（已计算指标）。
            multi_tf: 多时间框架数据字典，如 {'1h': df_1h, '4h': df_4h}。

        Returns:
            信号字典:
            {
                'signal': 'long' | 'short' | 'none',
                'strength': float (0-1),
                'reason': str,
                'stoploss': float | None,  # 自定义止损价格
                'takeprofit': float | None,  # 自定义止盈价格
            }
        """

    @abstractmethod
    def generate_exit_signal(self, df: DataFrame, position: Dict[str, Any]) -> Dict[str, Any]:
        """生成出场信号。

        Args:
            df: 主时间框架的 K 线数据（已计算指标）。
            position: 当前持仓信息，至少包含:
                - 'side': 'long' | 'short'
                - 'entry_price': float
                - 'entry_time': str

        Returns:
            出场信号字典:
            {
                'should_exit': bool,
                'reason': str,
            }
        """

    # ------------------------------------------------------------------
    # 通用方法
    # ------------------------------------------------------------------

    def validate_data(self, df: DataFrame, min_rows: int = 50) -> bool:
        """验证数据完整性。

        Args:
            df: 待验证的 DataFrame。
            min_rows: 最少行数要求。

        Returns:
            True 表示数据可用。
        """
        if df is None or len(df) < min_rows:
            return False
        required = {'open', 'high', 'low', 'close', 'volume'}
        return required.issubset(set(df.columns))

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__}(name={self.name!r}, tf={self.timeframe!r})>"
