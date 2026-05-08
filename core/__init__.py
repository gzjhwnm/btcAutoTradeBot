"""
core - 核心层模块

BTC永续合约自动交易系统的核心层，包含：
- DataFeed: 数据管理中心
- SignalGenerator: 信号生成器
- RiskManager: 风控管理器
- Executor: 交易执行器
- PositionManager: 持仓管理器
- DecisionEngine: 决策引擎
- Engine: 交易主引擎
"""

from core.data_feed import DataFeed
from core.decision_engine import DecisionEngine
from core.engine import Engine
from core.executor import Executor
from core.position_manager import PositionManager
from core.risk_manager import RiskManager
from core.signal_generator import SignalGenerator

__all__ = [
    "DataFeed",
    "DecisionEngine",
    "Engine",
    "Executor",
    "PositionManager",
    "RiskManager",
    "SignalGenerator",
]
