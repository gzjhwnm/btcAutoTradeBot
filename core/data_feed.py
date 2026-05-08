"""
core.data_feed - 数据管理中心

聚合所有数据源，提供统一数据接口。
负责获取K线数据、计算技术指标、获取情绪/宏观数据。
"""

import logging
from datetime import datetime
from typing import Optional

import pandas as pd

from data.market_data import MarketDataClient

log = logging.getLogger(__name__)


class DataFeed:
    """数据管理中心 - 聚合所有数据源，提供统一数据接口。"""

    def __init__(self, config: dict) -> None:
        """初始化数据管理中心。

        Args:
            config: 配置字典，包含 proxy, api_key, api_secret 等。
        """
        self.config = config
        self.symbol: str = config.get("symbol", "BTC/USDT:USDT")

        # 市场数据客户端
        proxy = config.get("proxy", "http://127.0.0.1:7890")
        self.market_client: Optional[MarketDataClient] = None
        self._proxy = proxy

        # 情绪数据客户端（预留）
        self.sentiment_client = None

        # 宏观数据客户端（预留）
        self.macro_client = None

        # 价格缓存
        self._price_cache: dict = {
            "price": 0.0,
            "timestamp": None,
            "funding_rate": None,
        }

        # 多周期配置
        self.timeframes: list[str] = config.get(
            "timeframes", ["15m", "1h", "4h"]
        )
        self.default_limit: int = config.get("kline_limit", 200)

    async def start(self) -> None:
        """初始化所有数据客户端。"""
        try:
            # 初始化市场数据客户端
            exchange_cfg = self.config.get("exchange", {})
            self.market_client = MarketDataClient(
                api_key=exchange_cfg.get("key", ""),
                api_secret=exchange_cfg.get("secret", ""),
                proxy=self._proxy,
                symbol=self.symbol,
            )
            log.info("✅ 数据管理中心启动")
        except Exception as e:
            log.error(f"数据管理中心启动失败: {e}")
            raise

    async def stop(self) -> None:
        """关闭所有连接，释放资源。"""
        try:
            if self.market_client is not None:
                self.market_client.close()
                self.market_client = None
            log.info("数据管理中心已关闭")
        except Exception as e:
            log.error(f"数据管理中心关闭失败: {e}")

    async def get_market_data(
        self, timeframe: str = "1h", limit: int = 200
    ) -> pd.DataFrame:
        """获取 K 线数据。

        Args:
            timeframe: K线周期（如 '1h', '4h', '15m'）。
            limit: 获取的K线数量。

        Returns:
            包含 OHLCV 数据的 DataFrame。
        """
        try:
            if self.market_client is None:
                log.warning("市场数据客户端未初始化")
                return pd.DataFrame()

            df = self.market_client.get_klines(
                timeframe=timeframe, limit=limit
            )

            if df is not None and not df.empty:
                log.debug(
                    f"获取 {timeframe} K线数据成功: {len(df)} 条"
                )
            else:
                log.warning(f"获取 {timeframe} K线数据为空")

            return df if df is not None else pd.DataFrame()

        except Exception as e:
            log.error(f"获取K线数据失败 ({timeframe}): {e}")
            return pd.DataFrame()

    async def get_multi_tf_data(self) -> dict[str, pd.DataFrame]:
        """获取多周期数据。

        Returns:
            {'15m': df, '1h': df, '4h': df}
        """
        try:
            result: dict[str, pd.DataFrame] = {}

            for tf in self.timeframes:
                # 4h 周期获取更多数据以保证指标准确
                limit = 300 if tf == "4h" else self.default_limit
                df = await self.get_market_data(timeframe=tf, limit=limit)
                result[tf] = df

            filled = sum(1 for df in result.values() if not df.empty)
            log.info(
                f"多周期数据获取完成: {filled}/{len(self.timeframes)} 个周期有数据"
            )
            return result

        except Exception as e:
            log.error(f"获取多周期数据失败: {e}")
            return {}

    async def get_all_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """对 DataFrame 计算所有技术指标。

        调用 indicators/ 下的所有指标函数，返回包含所有指标的 DataFrame。

        Args:
            df: 包含 OHLCV 的 DataFrame。

        Returns:
            包含原始数据 + 所有技术指标的 DataFrame。
        """
        try:
            if df is None or df.empty:
                return pd.DataFrame()

            result = df.copy()

            # ---- 趋势指标 ----
            try:
                from indicators.trend import (
                    calc_ema,
                    calc_macd,
                    calc_supertrend,
                )

                ema_f, ema_m, ema_s = calc_ema(result)
                result["ema_f"] = ema_f
                result["ema_m"] = ema_m
                result["ema_s"] = ema_s

                macd, macd_signal, macd_hist = calc_macd(result)
                result["macd"] = macd
                result["macd_signal"] = macd_signal
                result["macd_hist"] = macd_hist

                st_up, st_down, st_direction = calc_supertrend(result)
                result["st_up"] = st_up
                result["st_down"] = st_down
                result["st_direction"] = st_direction
            except ImportError as e:
                log.warning(f"趋势指标模块导入失败: {e}")
            except Exception as e:
                log.warning(f"计算趋势指标失败: {e}")

            # ---- 动量指标 ----
            try:
                from indicators.momentum import calc_rsi, calc_adx

                result["rsi"] = calc_rsi(result)
                adx, plus_di, minus_di = calc_adx(result)
                result["adx"] = adx
                result["plus_di"] = plus_di
                result["minus_di"] = minus_di
            except ImportError as e:
                log.warning(f"动量指标模块导入失败: {e}")
            except Exception as e:
                log.warning(f"计算动量指标失败: {e}")

            # ---- 波动率指标 ----
            try:
                from indicators.volatility import calc_bollinger, calc_atr, calc_squeeze

                bb_upper, bb_middle, bb_lower = calc_bollinger(result)
                result["bb_upper"] = bb_upper
                result["bb_middle"] = bb_middle
                result["bb_lower"] = bb_lower

                result["atr"] = calc_atr(result)
                result["squeeze"] = calc_squeeze(result)
            except ImportError as e:
                log.warning(f"波动率指标模块导入失败: {e}")
            except Exception as e:
                log.warning(f"计算波动率指标失败: {e}")

            # ---- 成交量指标 ----
            try:
                from indicators.volume import calc_volume_ratio

                result["vol_ratio"] = calc_volume_ratio(result)
            except ImportError as e:
                log.warning(f"成交量指标模块导入失败: {e}")
            except Exception as e:
                log.warning(f"计算成交量指标失败: {e}")

            # ---- MACD 金叉/死叉标记 ----
            if "macd_hist" in result.columns:
                result["macd_cross"] = 0
                if len(result) >= 2:
                    hist = result["macd_hist"].values
                    result["macd_cross"] = 0
                    result.loc[result.index[1:], "macd_cross"] = (
                        (hist[1:] > 0) & (hist[:-1] <= 0)
                    ).astype(int) - (
                        (hist[1:] < 0) & (hist[:-1] >= 0)
                    ).astype(int)

            # 删除 NaN 行（指标预热期）
            result = result.dropna(subset=["close"]).reset_index(drop=True)

            indicator_cols = [
                c for c in result.columns
                if c not in ["open", "high", "low", "close", "volume"]
            ]
            log.debug(f"已计算 {len(indicator_cols)} 个技术指标")

            return result

        except Exception as e:
            log.error(f"计算技术指标失败: {e}")
            return df if df is not None else pd.DataFrame()

    async def get_sentiment(self) -> dict:
        """获取情绪数据。

        Returns:
            {score, signals, details}
        """
        try:
            # 尝试从情绪客户端获取
            if self.sentiment_client is not None:
                result = await self.sentiment_client.get_sentiment()
                if result:
                    return result

            # 预留接口，客户端未初始化时返回中性
            return {
                "score": 0.0,
                "signals": ["情绪数据未启用"],
                "details": {"source": "none", "news": []},
            }
        except Exception as e:
            log.error(f"获取情绪数据失败: {e}")
            return {
                "score": 0.0,
                "signals": [f"情绪数据获取失败: {e}"],
                "details": {},
            }

    async def get_macro(self) -> dict:
        """获取宏观数据。

        Returns:
            {score, signals}
        """
        try:
            # 尝试从宏观客户端获取
            if self.macro_client is not None:
                result = await self.macro_client.get_macro()
                if result:
                    return result

            # 预留接口，客户端未初始化时返回中性
            return {
                "score": 0.0,
                "signals": ["宏观数据未启用"],
            }
        except Exception as e:
            log.error(f"获取宏观数据失败: {e}")
            return {
                "score": 0.0,
                "signals": [f"宏观数据获取失败: {e}"],
            }

    async def get_realtime_price(self) -> float:
        """获取实时价格。

        Returns:
            当前 BTC 价格。获取失败返回 0.0。
        """
        try:
            if self.market_client is None:
                log.warning("市场数据客户端未初始化")
                return self._price_cache.get("price", 0.0)

            price = self.market_client.get_realtime_price()

            if price and price > 0:
                self._price_cache["price"] = price
                self._price_cache["timestamp"] = datetime.now().isoformat()
                return float(price)

            return self._price_cache.get("price", 0.0)

        except Exception as e:
            log.error(f"获取实时价格失败: {e}")
            return self._price_cache.get("price", 0.0)

    async def get_funding_rate(self) -> dict:
        """获取资金费率。

        Returns:
            {rate, next_funding_time, predicted_rate}
        """
        try:
            if self.market_client is None:
                cached = self._price_cache.get("funding_rate")
                if cached:
                    return cached
                return {"rate": 0.0, "next_funding_time": None, "predicted_rate": 0.0}

            result = self.market_client.get_funding_rate()

            if result:
                self._price_cache["funding_rate"] = result
                return result

            cached = self._price_cache.get("funding_rate")
            return cached if cached else {
                "rate": 0.0,
                "next_funding_time": None,
                "predicted_rate": 0.0,
            }

        except Exception as e:
            log.error(f"获取资金费率失败: {e}")
            return {"rate": 0.0, "next_funding_time": None, "predicted_rate": 0.0}

    def get_price_cache(self) -> dict:
        """获取缓存的价格数据。

        Returns:
            包含 price, timestamp, funding_rate 的字典。
        """
        return dict(self._price_cache)
