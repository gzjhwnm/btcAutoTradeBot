"""
data.market_data - 市场数据采集客户端

提供 K线、资金费率、行情、订单簿等市场数据的异步采集。
支持通过 ccxt 或直接 aiohttp 请求获取数据。
"""

import logging
from typing import Optional

import aiohttp
import ccxt.async_support as ccxt
import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


class MarketDataClient:
    """Binance 永续合约市场数据客户端。

    获取 OHLCV、资金费率、行情、订单簿等市场数据。
    """

    def __init__(
        self,
        exchange: Optional[ccxt.Exchange] = None,
        proxy: str = "http://127.0.0.1:7890",
    ) -> None:
        """初始化市场数据客户端。

        Args:
            exchange: 可选的外部 ccxt exchange 实例。为 None 时自动创建。
            proxy: HTTP 代理地址。
        """
        self.proxy = proxy
        self.exchange: Optional[ccxt.Exchange] = exchange
        self._owns_exchange = exchange is None
        self._session: Optional[aiohttp.ClientSession] = None

    async def _get_session(self) -> aiohttp.ClientSession:
        """获取或创建 aiohttp 会话。"""
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
        return self._session

    async def fetch_ohlcv(
        self,
        symbol: str = "BTC/USDT:USDT",
        timeframe: str = "1h",
        limit: int = 200,
    ) -> pd.DataFrame:
        """获取K线数据（OHLCV）。

        Args:
            symbol: 交易对，默认 BTC/USDT 永续合约
            timeframe: K线周期，如 '1m', '5m', '15m', '1h', '4h', '1d'
            limit: 返回K线数量

        Returns:
            DataFrame，列: timestamp, open, high, low, close, volume
            获取失败时返回空 DataFrame。
        """
        try:
            exchange = self.exchange
            if exchange is None:
                exchange = ccxt.binance({
                    "enableRateLimit": True,
                    "options": {"defaultType": "future"},
                    "aiohttp_proxy": self.proxy,
                })
                self.exchange = exchange

            ohlcv = await exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
            if not ohlcv:
                return pd.DataFrame(
                    columns=["timestamp", "open", "high", "low", "close", "volume"]
                )

            df = pd.DataFrame(
                ohlcv,
                columns=["timestamp", "open", "high", "low", "close", "volume"],
            )
            return df
        except Exception as e:
            log.error(f"获取 {symbol} {timeframe} OHLCV 失败: {e}")
            return pd.DataFrame(
                columns=["timestamp", "open", "high", "low", "close", "volume"]
            )

    async def fetch_funding_rate(self, symbol: str = "BTC/USDT:USDT") -> dict:
        """获取资金费率。

        Args:
            symbol: 交易对

        Returns:
            dict: {fundingRate, nextFundingTime, markPrice}
            失败时返回空 dict。
        """
        try:
            exchange = self.exchange
            if exchange is None:
                exchange = ccxt.binance({
                    "enableRateLimit": True,
                    "options": {"defaultType": "future"},
                    "aiohttp_proxy": self.proxy,
                })
                self.exchange = exchange

            funding = await exchange.fetch_funding_rate(symbol)
            return {
                "fundingRate": funding.get("fundingRate", 0),
                "nextFundingTime": funding.get("fundingDatetime", ""),
                "markPrice": funding.get("markPrice", 0),
            }
        except Exception as e:
            log.error(f"获取 {symbol} 资金费率失败: {e}")
            return {}

    async def fetch_ticker(self, symbol: str = "BTC/USDT") -> dict:
        """获取行情数据。

        Args:
            symbol: 交易对

        Returns:
            dict: {last, bid, ask, volume, percentage}
            失败时返回空 dict。
        """
        try:
            exchange = self.exchange
            if exchange is None:
                exchange = ccxt.binance({
                    "enableRateLimit": True,
                    "options": {"defaultType": "future"},
                    "aiohttp_proxy": self.proxy,
                })
                self.exchange = exchange

            ticker = await exchange.fetch_ticker(symbol)
            return {
                "last": ticker.get("last", 0),
                "bid": ticker.get("bid", 0),
                "ask": ticker.get("ask", 0),
                "volume": ticker.get("baseVolume", 0),
                "percentage": ticker.get("percentage", 0),
            }
        except Exception as e:
            log.error(f"获取 {symbol} 行情失败: {e}")
            return {}

    async def fetch_order_book(
        self,
        symbol: str = "BTC/USDT:USDT",
        limit: int = 20,
    ) -> dict:
        """获取订单簿。

        Args:
            symbol: 交易对
            limit: 档位数

        Returns:
            dict: {
                bids: [{price, amount}, ...],
                asks: [{price, amount}, ...],
                bid_volume, ask_volume, bid_ask_ratio
            }
            失败时返回空 dict。
        """
        try:
            exchange = self.exchange
            if exchange is None:
                exchange = ccxt.binance({
                    "enableRateLimit": True,
                    "options": {"defaultType": "future"},
                    "aiohttp_proxy": self.proxy,
                })
                self.exchange = exchange

            ob = await exchange.fetch_order_book(symbol, limit=limit)
            bids = [{"price": b[0], "amount": b[1]} for b in ob.get("bids", [])]
            asks = [{"price": a[0], "amount": a[1]} for a in ob.get("asks", [])]

            bid_volume = sum(b["amount"] for b in bids)
            ask_volume = sum(a["amount"] for a in asks)
            bid_ask_ratio = bid_volume / ask_volume if ask_volume > 0 else 0

            return {
                "bids": bids,
                "asks": asks,
                "bid_volume": bid_volume,
                "ask_volume": ask_volume,
                "bid_ask_ratio": bid_ask_ratio,
            }
        except Exception as e:
            log.error(f"获取 {symbol} 订单簿失败: {e}")
            return {}

    async def fetch_multi_timeframe(
        self,
        symbol: str = "BTC/USDT:USDT",
        timeframes: Optional[list[str]] = None,
        limit: int = 200,
    ) -> dict[str, pd.DataFrame]:
        """批量获取多周期K线。

        Args:
            symbol: 交易对
            timeframes: 周期列表，如 ['15m', '1h', '4h']
            limit: 每个周期返回的K线数量

        Returns:
            dict[str, DataFrame]: {timeframe: DataFrame}
        """
        if timeframes is None:
            timeframes = ["15m", "1h", "4h"]

        results: dict[str, pd.DataFrame] = {}
        for tf in timeframes:
            df = await self.fetch_ohlcv(symbol=symbol, timeframe=tf, limit=limit)
            results[tf] = df
        return results

    async def close(self) -> None:
        """关闭客户端，释放资源。"""
        if self._owns_exchange and self.exchange is not None:
            try:
                await self.exchange.close()
            except Exception:
                pass
            self.exchange = None
        if self._session is not None and not self._session.closed:
            try:
                await self._session.close()
            except Exception:
                pass
            self._session = None
