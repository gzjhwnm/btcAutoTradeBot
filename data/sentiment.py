"""
data.sentiment - 市场情绪数据采集客户端

提供恐惧贪婪指数、加密新闻、持仓量等情绪数据的异步采集。
所有请求基于 aiohttp，失败时返回默认值。
"""

import logging
from typing import Optional

import aiohttp

log = logging.getLogger(__name__)


class SentimentClient:
    """加密货币市场情绪数据采集客户端。

    采集恐惧贪婪指数、新闻情绪、持仓量等数据，
    综合生成情绪评分。
    """

    def __init__(self, proxy: str = "http://127.0.0.1:7890") -> None:
        """初始化情绪数据客户端。

        Args:
            proxy: HTTP 代理地址。
        """
        self.proxy = proxy
        self._session: Optional[aiohttp.ClientSession] = None

    async def _get_session(self) -> aiohttp.ClientSession:
        """获取或创建 aiohttp 会话。"""
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
        return self._session

    async def fetch_fear_greed(self) -> dict:
        """获取恐惧贪婪指数。

        调用 https://api.alternative.me/fng/?limit=1

        Returns:
            dict: {
                value: int (0-100),
                classification: str,
                score: float (-3 到 +3)
                    0-20 → +3 (极度恐惧，反向看多)
                    21-35 → +2
                    36-45 → +1
                    46-54 → 0 (中性)
                    55-65 → -1
                    66-80 → -2
                    81-100 → -3 (极度贪婪，反向看空)
            }
        """
        try:
            session = await self._get_session()
            async with session.get(
                "https://api.alternative.me/fng/?limit=1",
                proxy=self.proxy,
                timeout=aiohttp.ClientTimeout(total=10),
            ) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    fng_data = data.get("data", [{}])[0]
                    value = int(fng_data.get("value", 50))
                    classification = fng_data.get("value_classification", "Neutral")

                    # 将 0-100 映射为 -3 到 +3 的反向评分
                    if value <= 20:
                        score = 3.0
                    elif value <= 35:
                        score = 2.0
                    elif value <= 45:
                        score = 1.0
                    elif value <= 55:
                        score = 0.0
                    elif value <= 65:
                        score = -1.0
                    elif value <= 80:
                        score = -2.0
                    else:
                        score = -3.0

                    return {
                        "value": value,
                        "classification": classification,
                        "score": score,
                    }
        except Exception as e:
            log.error(f"获取恐惧贪婪指数失败: {e}")

        return {"value": 50, "classification": "Neutral", "score": 0.0}

    async def fetch_news(self) -> list[dict]:
        """获取加密货币新闻并分析情绪。

        调用 https://api.coingecko.com/api/v3/news 获取前5条新闻。

        Returns:
            list[dict]: [{title: str, sentiment: 'bullish'|'bearish'|'neutral'}]
            失败时返回空列表。
        """
        bullish_keywords = [
            "rally", "surge", "breakout", "etf", "看涨", "涨",
            "bullish", "adopt", "批准", "突破", "反弹", "涨",
        ]
        bearish_keywords = [
            "crash", "dump", "ban", "hack", "暴跌", "sec",
            "bearish", "监管", "看跌", "崩盘", "跌",
        ]

        try:
            session = await self._get_session()
            async with session.get(
                "https://api.coingecko.com/api/v3/news",
                proxy=self.proxy,
                timeout=aiohttp.ClientTimeout(total=10),
            ) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    news_items = data.get("data", [])[:5]
                    results = []

                    for item in news_items:
                        title = item.get("title", "")
                        title_lower = title.lower()

                        is_bullish = any(kw in title_lower for kw in bullish_keywords)
                        is_bearish = any(kw in title_lower for kw in bearish_keywords)

                        if is_bullish and not is_bearish:
                            sentiment = "bullish"
                        elif is_bearish and not is_bullish:
                            sentiment = "bearish"
                        else:
                            sentiment = "neutral"

                        results.append({
                            "title": title,
                            "sentiment": sentiment,
                        })

                    return results
        except Exception as e:
            log.error(f"获取加密新闻失败: {e}")

        return []

    async def fetch_oi(self, symbol: str = "BTC/USDT") -> dict:
        """获取持仓量（Open Interest）。

        尝试从 Coinglass 获取持仓量数据，失败时返回空。

        Args:
            symbol: 交易对

        Returns:
            dict: 持仓量相关数据，失败时返回空 dict。
        """
        try:
            session = await self._get_session()
            # Coinglass API (may require API key or may be rate limited)
            async with session.get(
                f"https://open-api.coinglass.com/public/v2/open_interest?symbol={symbol}",
                proxy=self.proxy,
                timeout=aiohttp.ClientTimeout(total=10),
            ) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    if data.get("success", False):
                        oi_data = data.get("data", {})
                        return oi_data
        except Exception as e:
            log.debug(f"获取持仓量失败（可忽略）: {e}")

        return {}

    async def get_sentiment_score(self) -> dict:
        """综合所有情绪数据，生成情绪评分。

        Returns:
            dict: {
                score: float (-5 到 +5),
                signals: list[str],
                details: dict
            }
        """
        score = 0.0
        signals: list[str] = []
        details: dict = {}

        # 1. 恐惧贪婪指数
        fng = await self.fetch_fear_greed()
        details["fear_greed"] = fng
        if fng:
            fng_score = fng.get("score", 0)
            score += fng_score
            fng_value = fng.get("value", 50)
            classification = fng.get("classification", "")
            if fng_score > 0:
                signals.append(f"恐惧贪婪: {fng_value}({classification})(+{fng_score})")
            elif fng_score < 0:
                signals.append(f"恐惧贪婪: {fng_value}({classification})({fng_score})")
            else:
                signals.append(f"恐惧贪婪: {fng_value}({classification})(中性)")

        # 2. 新闻情绪
        news = await self.fetch_news()
        details["news"] = news
        news_score = 0
        bullish_count = sum(1 for n in news if n.get("sentiment") == "bullish")
        bearish_count = sum(1 for n in news if n.get("sentiment") == "bearish")
        news_score = bullish_count - bearish_count  # 每条 +1 或 -1
        news_score = max(-2, min(2, news_score))  # 限制范围
        score += news_score
        if bullish_count > 0 or bearish_count > 0:
            signals.append(
                f"新闻情绪: 多{bullish_count}条/空{bearish_count}条({news_score:+d})"
            )

        # 3. 持仓量（如有数据可进一步分析）
        oi = await self.fetch_oi()
        details["open_interest"] = oi
        if oi:
            signals.append("持仓量数据已获取")

        # 限制最终评分范围
        score = max(-5.0, min(5.0, score))

        return {
            "score": score,
            "signals": signals,
            "details": details,
        }

    async def close(self) -> None:
        """关闭客户端，释放资源。"""
        if self._session is not None and not self._session.closed:
            try:
                await self._session.close()
            except Exception:
                pass
            self._session = None
