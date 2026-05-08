"""
core.executor - 交易执行器

负责与交易所交互，下单、撤单、查询。
支持模拟模式（dry_run），模拟模式下不实际下单。
"""

import logging
import uuid
from typing import Optional

import ccxt.async_support as ccxt

log = logging.getLogger(__name__)


class Executor:
    """交易执行器 - 负责与交易所交互，下单/撤单/查询。"""

    def __init__(self, config: dict) -> None:
        """初始化交易执行器。

        Args:
            config: 配置字典，包含 exchange, api_key, api_secret, dry_run 等。
        """
        self.config = config
        self.dry_run: bool = config.get("dry_run", True)
        self.dry_run_wallet: float = config.get("dry_run_wallet", 1000.0)

        exchange_config = config.get("exchange", {})
        self.api_key: str = exchange_config.get("key", "")
        self.api_secret: str = exchange_config.get("secret", "")
        self.proxy: str = config.get("proxy", "http://127.0.0.1:7890")
        self.symbol: str = config.get("symbol", "BTC/USDT:USDT")

        self.exchange: Optional[ccxt.Exchange] = None
        self._started = False

    async def start(self) -> None:
        """初始化交易所连接。"""
        try:
            if self.dry_run:
                log.info("🔍 交易执行器启动 - 模拟模式（不会真实下单）")
                self._started = True
                return

            self.exchange = ccxt.binance(
                {
                    "apiKey": self.api_key,
                    "secret": self.api_secret,
                    "enableRateLimit": True,
                    "options": {"defaultType": "future"},
                    "aiohttp_proxy": self.proxy,
                })
            log.info("⚠️ 交易执行器启动 - 实盘模式")
            self._started = True
        except Exception as e:
            log.error(f"交易执行器启动失败: {e}")
            raise

    async def stop(self) -> None:
        """关闭连接，释放资源。"""
        try:
            if self.exchange is not None:
                await self.exchange.close()
                self.exchange = None
            self._started = False
            log.info("交易执行器已关闭")
        except Exception as e:
            log.error(f"交易执行器关闭失败: {e}")

    async def get_balance(self) -> float:
        """获取 USDT 可用余额。

        Returns:
            USDT 余额。模拟模式下使用模拟钱包。
        """
        try:
            if self.dry_run:
                return self.dry_run_wallet

            if self.exchange is None:
                log.warning("交易所未初始化")
                return 0.0

            balance = await self.exchange.fetch_balance()
            return float(balance.get("USDT", {}).get("free", 0))
        except Exception as e:
            log.error(f"获取余额失败: {e}")
            return 0.0

    async def set_leverage(
        self, leverage: int, symbol: str = "BTC/USDT:USDT"
    ) -> None:
        """设置杠杆。

        Args:
            leverage: 杠杆倍数。
            symbol: 交易对。
        """
        try:
            if self.dry_run:
                log.info(f"[模拟] 设置杠杆 {leverage}x for {symbol}")
                return

            if self.exchange is None:
                log.warning("交易所未初始化")
                return

            await self.exchange.set_leverage(leverage, symbol)
            log.info(f"已设置杠杆 {leverage}x for {symbol}")
        except Exception as e:
            log.error(f"设置杠杆失败: {e}")

    async def open_position(
        self,
        side: str,
        amount: float,
        symbol: str = "BTC/USDT:USDT",
        order_type: str = "market",
    ) -> dict:
        """开仓。

        Args:
            side: 'long' 或 'short'。
            amount: BTC 数量。
            symbol: 交易对。
            order_type: 订单类型 ('market' 或 'limit')。

        Returns:
            {success, order_id, price, amount, error}
        """
        try:
            if self.dry_run:
                return self.simulate_order(side, amount, 0.0)

            if self.exchange is None:
                return {
                    "success": False,
                    "order_id": None,
                    "price": 0.0,
                    "amount": amount,
                    "error": "交易所未初始化",
                }

            if side == "long":
                order = await self.exchange.create_market_buy_order(symbol, amount)
            elif side == "short":
                order = await self.exchange.create_market_sell_order(symbol, amount)
            else:
                return {
                    "success": False,
                    "order_id": None,
                    "price": 0.0,
                    "amount": amount,
                    "error": f"无效方向: {side}",
                }

            fill_price = float(order.get("average", order.get("price", 0)))
            log.info(f"✅ 开仓成功: {order.get('id')} | {side} | {amount:.6f} BTC @ ${fill_price:,.2f}")

            return {
                "success": True,
                "order_id": order.get("id"),
                "price": fill_price,
                "amount": amount,
                "error": None,
            }
        except Exception as e:
            log.error(f"❌ 开仓失败: {e}")
            return {
                "success": False,
                "order_id": None,
                "price": 0.0,
                "amount": amount,
                "error": str(e),
            }

    async def close_position(
        self,
        side: str,
        amount: float,
        symbol: str = "BTC/USDT:USDT",
        order_type: str = "market",
    ) -> dict:
        """平仓。

        Args:
            side: 'long' 或 'short'（平仓方向与开仓相反）。
            amount: BTC 数量。
            symbol: 交易对。
            order_type: 订单类型。

        Returns:
            {success, order_id, price, amount, error}
        """
        try:
            if self.dry_run:
                return self.simulate_order(side, amount, 0.0)

            if self.exchange is None:
                return {
                    "success": False,
                    "order_id": None,
                    "price": 0.0,
                    "amount": amount,
                    "error": "交易所未初始化",
                }

            # 平仓方向与开仓相反
            if side == "long":
                order = await self.exchange.create_market_sell_order(symbol, amount)
            elif side == "short":
                order = await self.exchange.create_market_buy_order(symbol, amount)
            else:
                return {
                    "success": False,
                    "order_id": None,
                    "price": 0.0,
                    "amount": amount,
                    "error": f"无效方向: {side}",
                }

            fill_price = float(order.get("average", order.get("price", 0)))
            log.info(f"✅ 平仓成功: {order.get('id')} | {side} | {amount:.6f} BTC @ ${fill_price:,.2f}")

            return {
                "success": True,
                "order_id": order.get("id"),
                "price": fill_price,
                "amount": amount,
                "error": None,
            }
        except Exception as e:
            log.error(f"❌ 平仓失败: {e}")
            return {
                "success": False,
                "order_id": None,
                "price": 0.0,
                "amount": amount,
                "error": str(e),
            }

    async def set_stoploss(
        self,
        symbol: str,
        side: str,
        stop_price: float,
        amount: float,
    ) -> dict:
        """设置止损单（交易所端）。

        Args:
            symbol: 交易对。
            side: 'long' 或 'short'。
            stop_price: 止损价格。
            amount: BTC 数量。

        Returns:
            {success, order_id, error}
        """
        try:
            if self.dry_run:
                log.info(
                    f"[模拟] 设置止损 | {side} | {symbol} | "
                    f"止损价: ${stop_price:,.2f} | 数量: {amount:.6f}"
                )
                return {
                    "success": True,
                    "order_id": f"sim_sl_{uuid.uuid4().hex[:8]}",
                    "error": None,
                }

            if self.exchange is None:
                return {
                    "success": False,
                    "order_id": None,
                    "error": "交易所未初始化",
                }

            # Binance 永续合约止损单
            params = {
                "stopPrice": stop_price,
                "type": "STOP_MARKET",
            }

            if side == "long":
                order = await self.exchange.create_order(
                    symbol, "STOP_MARKET", "sell", amount, stop_price, params
                )
            else:
                order = await self.exchange.create_order(
                    symbol, "STOP_MARKET", "buy", amount, stop_price, params
                )

            log.info(f"✅ 止损单设置成功: {order.get('id')} | ${stop_price:,.2f}")
            return {
                "success": True,
                "order_id": order.get("id"),
                "error": None,
            }
        except Exception as e:
            log.error(f"❌ 设置止损单失败: {e}")
            return {"success": False, "order_id": None, "error": str(e)}

    async def set_takeprofit(
        self,
        symbol: str,
        side: str,
        tp_price: float,
        amount: float,
    ) -> dict:
        """设置止盈单（交易所端）。

        Args:
            symbol: 交易对。
            side: 'long' 或 'short'。
            tp_price: 止盈价格。
            amount: BTC 数量。

        Returns:
            {success, order_id, error}
        """
        try:
            if self.dry_run:
                log.info(
                    f"[模拟] 设置止盈 | {side} | {symbol} | "
                    f"止盈价: ${tp_price:,.2f} | 数量: {amount:.6f}"
                )
                return {
                    "success": True,
                    "order_id": f"sim_tp_{uuid.uuid4().hex[:8]}",
                    "error": None,
                }

            if self.exchange is None:
                return {
                    "success": False,
                    "order_id": None,
                    "error": "交易所未初始化",
                }

            params = {
                "stopPrice": tp_price,
                "type": "TAKE_PROFIT_MARKET",
            }

            if side == "long":
                order = await self.exchange.create_order(
                    symbol, "TAKE_PROFIT_MARKET", "sell", amount, tp_price, params
                )
            else:
                order = await self.exchange.create_order(
                    symbol, "TAKE_PROFIT_MARKET", "buy", amount, tp_price, params
                )

            log.info(f"✅ 止盈单设置成功: {order.get('id')} | ${tp_price:,.2f}")
            return {
                "success": True,
                "order_id": order.get("id"),
                "error": None,
            }
        except Exception as e:
            log.error(f"❌ 设置止盈单失败: {e}")
            return {"success": False, "order_id": None, "error": str(e)}

    async def cancel_all_orders(self, symbol: str = "BTC/USDT:USDT") -> None:
        """撤销所有挂单。

        Args:
            symbol: 交易对。
        """
        try:
            if self.dry_run:
                log.info(f"[模拟] 撤销 {symbol} 所有挂单")
                return

            if self.exchange is None:
                log.warning("交易所未初始化")
                return

            await self.exchange.cancel_all_orders(symbol)
            log.info(f"已撤销 {symbol} 所有挂单")
        except Exception as e:
            log.error(f"撤销挂单失败: {e}")

    async def get_open_positions(self) -> list[dict]:
        """获取当前持仓。

        Returns:
            持仓列表。
        """
        try:
            if self.dry_run:
                return []

            if self.exchange is None:
                return []

            positions = await self.exchange.fetch_positions([symbol] if (symbol := self.symbol) else [])
            # 只返回有实际持仓的
            result = []
            for pos in positions:
                contracts = float(pos.get("contracts", 0) or pos.get("positionAmt", 0))
                if contracts != 0:
                    result.append({
                        "symbol": pos.get("symbol", ""),
                        "side": "long" if contracts > 0 else "short",
                        "amount": abs(contracts),
                        "entry_price": float(pos.get("entryPrice", 0)),
                        "unrealized_pnl": float(pos.get("unrealizedPnl", 0)),
                        "leverage": int(pos.get("leverage", 1)),
                    })
            return result
        except Exception as e:
            log.error(f"获取持仓失败: {e}")
            return []

    def is_dry_run(self) -> bool:
        """是否模拟模式。"""
        return self.dry_run

    def simulate_order(self, side: str, amount: float, price: float) -> dict:
        """模拟下单（返回模拟结果）。

        Args:
            side: 'long' 或 'short'。
            amount: BTC 数量。
            price: 价格（0 时表示市价模拟）。

        Returns:
            {success, order_id, price, amount, error, dry_run: True}
        """
        order_id = f"sim_{uuid.uuid4().hex[:12]}"
        log.info(
            f"[模拟] {'开' if price == 0 else ''}仓 | {side} | "
            f"{amount:.6f} BTC | order_id: {order_id}"
        )
        return {
            "success": True,
            "order_id": order_id,
            "price": price,
            "amount": amount,
            "error": None,
            "dry_run": True,
        }
