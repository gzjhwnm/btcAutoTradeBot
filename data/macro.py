"""
data.macro - 宏观数据采集客户端

提供美元指数(DXY)、USDT溢价率等宏观数据的异步采集。
所有请求基于 aiohttp，失败时返回默认值。
"""

import logging
from typing import Optional

import aiohttp

log = logging.getLogger(__name__)


class MacroClient:
    """宏观数据采集客户端。

    采集美元指数、USDT溢价率等数据，综合生成宏观评分。
    """

    def __init__(self, proxy: str = "http://127.0.0.1:7890") -> None:
        """初始化宏观数据客户端。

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

    async def fetch_dxy(self) -> dict:
        """获取美元指数（DXY）。

        尝试通过 Yahoo Finance API 获取，失败时返回默认值。

        Returns:
            dict: {
                value: float,         # DXY 当前值
                change_24h: float,    # 24h 变化百分比
                score: float          # 评分
                    DXY涨 → BTC承压 (score -2)
                    DXY跌 → BTC利好 (score +2)
                    中间按比例映射
            }
        """
        default = {"value": 0.0, "change_24h": 0.0, "score": 0.0}

        try:
            session = await self._get_session()
            # Yahoo Finance API for DX-Y.NYB (DXY)
            url = "https://query1.finance.yahoo.com/v8/finance/chart/DX-Y.NYB"
            params = {
                "interval": "1d",
                "range": "2d",
            }
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            }
            async with session.get(
                url,
                params=params,
                headers=headers,
                proxy=self.proxy,
                timeout=aiohttp.ClientTimeout(total=10),
            ) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    result = data.get("chart", {}).get("result", [{}])[0]
                    meta = result.get("meta", {})
                    indicators = result.get("indicators", {}).get("quote", [{}])[0]

                    closes = indicators.get("close", [])
                    # 取最近两个有效收盘价
                    valid_closes = [c for c in closes if c is not None]
                    if len(valid_closes) >= 2:
                        current = valid_closes[-1]
                        previous = valid_closes[-2]
                        change_pct = (current - previous) / previous * 100
                    elif len(valid_closes) == 1:
                        current = valid_closes[0]
                        change_pct = 0.0
                    else:
                        return default

                    value = float(current)

                    # 评分逻辑: DXY涨 → BTC承压(-2), DXY跌 → BTC利好(+2)
                    # 24h变化超过1%视为显著
                    if change_pct > 0.5:
                        score = -2.0
                    elif change_pct > 0.2:
                        score = -1.0
                    elif change_pct < -0.5:
                        score = 2.0
                    elif change_pct < -0.2:
                        score = 1.0
                    else:
                        score = 0.0

                    return {
                        "value": round(value, 2),
                        "change_24h": round(change_pct, 2),
                        "score": score,
                    }
        except Exception as e:
            log.error(f"获取美元指数失败: {e}")

        return default

    async def fetch_usdt_premium(self) -> dict:
        """获取USDT溢价率。

        尝试获取USDT场外交易溢价，失败时返回默认值。

        Returns:
            dict: {
                premium: float,  # USDT溢价率
                score: float     # 评分
                    溢价 > 0.02 → 资金流入 (score +1)
                    溢价 < -0.01 → 资金流出 (score -1)
                    其他 → 中性 (score 0)
            }
        """
        default = {"premium": 0.0, "score": 0.0}

        try:
            session = await self._get_session()
            # 尝试从 coinmarketcap 或其他来源获取USDT价格信息
            # Fallback: 使用 Binance USDT/USDC 或 USDT/FDUSD 差价
            async with session.get(
                "https://api.binance.com/api/v3/ticker/price?symbol=USDCUSDT",
                proxy=self.proxy,
                timeout=aiohttp.ClientTimeout(total=10),
            ) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    # USDC/USDT 价格，如果 < 1 说明 USDT 溢价
                    price = float(data.get("price", 1.0))
                    # 溢价 = (1 - price) * 100，即 USDT 相对于 USDC 的溢价
                    premium = (1.0 - price) * 100

                    # 评分逻辑
                    if premium > 0.02:
                        score = 1.0
                    elif premium < -0.01:
                        score = -1.0
                    else:
                        score = 0.0

                    return {
                        "premium": round(premium, 4),
                        "score": score,
                    }
        except Exception as e:
            log.debug(f"获取USDT溢价率失败（可忽略）: {e}")

        return default

    async def get_macro_score(self) -> dict:
        """综合宏观数据，生成宏观评分。

        Returns:
            dict: {
                score: float (-5 到 +5),
                signals: list[str]
            }
        """
        score = 0.0
        signals: list[str] = []

        # 1. 美元指数
        dxy = await self.fetch_dxy()
        dxy_score = dxy.get("score", 0.0)
        score += dxy_score
        dxy_value = dxy.get("value", 0)
        dxy_change = dxy.get("change_24h", 0)
        if dxy_value > 0:
            direction = "承压" if dxy_score < 0 else ("利好" if dxy_score > 0 else "中性")
            signals.append(f"DXY={dxy_value:.1f}(24h{dxy_change:+.2f}%)→BTC{direction}({dxy_score:+.0f})")
        else:
            signals.append("DXY数据未获取")

        # 2. USDT溢价率
        usdt = await self.fetch_usdt_premium()
        usdt_score = usdt.get("score", 0.0)
        score += usdt_score
        premium = usdt.get("premium", 0)
        if premium != 0:
            direction = "流入" if usdt_score > 0 else ("流出" if usdt_score < 0 else "中性")
            signals.append(f"USDT溢价{premium:+.4f}%→资金{direction}({usdt_score:+.0f})")
        else:
            signals.append("USDT溢价数据未获取")

        # 限制评分范围
        score = max(-5.0, min(5.0, score))

        return {
            "score": score,
            "signals": signals,
        }

    async def close(self) -> None:
        """关闭客户端，释放资源。"""
        if self._session is not None and not self._session.closed:
            try:
                await self._session.close()
            except Exception:
                pass
            self._session = None
