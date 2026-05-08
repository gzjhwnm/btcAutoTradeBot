"""
config - 统一配置管理模块

提供集中化的配置管理，支持从 JSON 文件加载、保存和深度合并。
兼容旧版 config.json / trading_config.json 格式。
"""

from config.settings import (
    AppConfig,
    ExchangeConfig,
    MonitorConfig,
    RiskConfig,
    SignalConfig,
    StrategyConfig,
)

__all__ = [
    "AppConfig",
    "ExchangeConfig",
    "RiskConfig",
    "SignalConfig",
    "StrategyConfig",
    "MonitorConfig",
]
