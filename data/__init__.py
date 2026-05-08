"""
data - 数据采集模块

提供市场数据、情绪数据、宏观数据的异步采集客户端。
基于 aiohttp 做HTTP请求，所有请求都有 try/except 保护。
"""

from data.market_data import MarketDataClient
from data.sentiment import SentimentClient
from data.macro import MacroClient

__all__ = [
    "MarketDataClient",
    "SentimentClient",
    "MacroClient",
]
