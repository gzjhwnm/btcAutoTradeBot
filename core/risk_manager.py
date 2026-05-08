"""
core.risk_manager - 风控管理器

负责仓位计算、止损止盈、追踪止损、熔断机制。
确保每笔交易的风险可控，整体亏损在限额内。
"""

import logging
from datetime import datetime, timedelta

log = logging.getLogger(__name__)


class RiskManager:
    """风控管理 - 仓位计算、止损止盈、熔断机制。"""

    def __init__(self, config: dict) -> None:
        """初始化风控管理器。

        Args:
            config: 配置字典，包含风控相关参数。
        """
        self.config = config

        # 单笔风控
        self.max_loss_per_trade: float = config.get("max_loss_per_trade", 0.02)  # 2%
        self.default_stoploss_pct: float = config.get("default_stoploss_pct", 2.5)  # 2.5%
        self.default_takeprofit_ratio: float = config.get(
            "default_takeprofit_ratio", 3.0
        )  # 盈亏比3:1

        # 整体风控
        self.max_daily_loss: float = config.get("max_daily_loss", 0.05)  # 5%
        self.max_weekly_loss: float = config.get("max_weekly_loss", 0.10)  # 10%
        self.max_drawdown: float = config.get("max_drawdown", 0.15)  # 15%

        # 交易限制
        self.max_leverage: int = config.get("max_leverage", 5)
        self.max_positions: int = config.get("max_open_positions", 1)
        self.max_position_pct: float = config.get("max_position_pct", 0.8)  # 80%

        # 冷却期
        self.cooldown_minutes: int = config.get("cooldown_after_loss_minutes", 60)

        # 追踪止损
        self.trailing_start: float = config.get("trailing_start_pct", 0.02)  # 2%
        self.trailing_distance: float = config.get("trailing_distance_pct", 0.01)  # 1%

    def calculate_position_size(
        self, balance: float, price: float, atr: float, leverage: int
    ) -> dict:
        """计算仓位大小。

        基于: (balance × max_loss_per_trade) / (ATR × 2)
        限制: 不超过 balance × max_position_pct × leverage

        Args:
            balance: 账户可用余额 (USDT)。
            price: 当前价格。
            atr: ATR 值。
            leverage: 杠杆倍数。

        Returns:
            {size_usdt, size_btc, risk_usdt, leverage}
        """
        try:
            # 限制杠杆
            leverage = min(leverage, self.max_leverage)
            leverage = max(leverage, 1)

            # 基于 ATR 的风险计算
            if atr and atr > 0 and price > 0:
                risk_usdt = balance * self.max_loss_per_trade
                # ATR 止损距离（2倍ATR对应的价格百分比）
                sl_pct = (atr * 2) / price
                sl_pct = max(sl_pct, 0.01)  # 最少1%
                sl_pct = min(sl_pct, 0.05)  # 最多5%
                size_usdt = risk_usdt / sl_pct
            else:
                risk_usdt = balance * self.max_loss_per_trade
                sl_pct = self.default_stoploss_pct / 100
                size_usdt = risk_usdt / sl_pct

            # 限制最大仓位
            max_size = balance * self.max_position_pct
            size_usdt = min(size_usdt, max_size)
            size_usdt = max(size_usdt, 0)  # 不能为负

            # 计算 BTC 数量
            size_btc = size_usdt / price if price > 0 else 0

            return {
                "size_usdt": round(size_usdt, 2),
                "size_btc": round(size_btc, 6),
                "risk_usdt": round(risk_usdt, 2),
                "leverage": leverage,
            }
        except Exception as e:
            log.error(f"计算仓位失败: {e}")
            return {
                "size_usdt": 0.0,
                "size_btc": 0.0,
                "risk_usdt": 0.0,
                "leverage": leverage,
            }

    def calculate_stoploss(
        self,
        price: float,
        side: str,
        atr: float,
        current_profit: float = 0,
    ) -> dict:
        """计算止损价。

        - ATR 动态止损: 2倍ATR，限制在 1.5%~5%
        - 盈利后阶梯收紧: >6%→2%, >10%→1.2%

        Args:
            price: 当前/入场价格。
            side: 'long' 或 'short'。
            atr: ATR 值。
            current_profit: 当前盈利百分比（含杠杆）。

        Returns:
            {stoploss_price, stoploss_pct, type}
        """
        try:
            # 基础止损百分比
            if atr and atr > 0 and price > 0:
                sl_pct = (atr * 2.0) / price * 100
                sl_pct = max(sl_pct, 1.5)
                sl_pct = min(sl_pct, 5.0)
            else:
                sl_pct = self.default_stoploss_pct

            # 盈利后阶梯收紧
            if current_profit > 10:
                sl_pct = 1.2
            elif current_profit > 6:
                sl_pct = 2.0

            # 计算止损价
            if side == "long":
                stoploss_price = round(price * (1 - sl_pct / 100), 2)
            else:
                stoploss_price = round(price * (1 + sl_pct / 100), 2)

            return {
                "stoploss_price": stoploss_price,
                "stoploss_pct": round(sl_pct, 2),
                "type": "atr_dynamic",
            }
        except Exception as e:
            log.error(f"计算止损失败: {e}")
            # 返回默认止损
            if side == "long":
                return {
                    "stoploss_price": round(price * (1 - self.default_stoploss_pct / 100), 2),
                    "stoploss_pct": self.default_stoploss_pct,
                    "type": "default",
                }
            else:
                return {
                    "stoploss_price": round(price * (1 + self.default_stoploss_pct / 100), 2),
                    "stoploss_pct": self.default_stoploss_pct,
                    "type": "default",
                }

    def calculate_takeprofit(
        self, price: float, side: str, stoploss_pct: float
    ) -> dict:
        """计算止盈价。

        盈亏比 3:1。

        Args:
            price: 当前/入场价格。
            side: 'long' 或 'short'。
            stoploss_pct: 止损百分比。

        Returns:
            {takeprofit_price, takeprofit_pct}
        """
        try:
            tp_pct = stoploss_pct * self.default_takeprofit_ratio

            if side == "long":
                tp_price = round(price * (1 + tp_pct / 100), 2)
            else:
                tp_price = round(price * (1 - tp_pct / 100), 2)

            return {
                "takeprofit_price": tp_price,
                "takeprofit_pct": round(tp_pct, 2),
            }
        except Exception as e:
            log.error(f"计算止盈失败: {e}")
            tp_pct = self.default_stoploss_pct * self.default_takeprofit_ratio
            if side == "long":
                return {
                    "takeprofit_price": round(price * (1 + tp_pct / 100), 2),
                    "takeprofit_pct": round(tp_pct, 2),
                }
            else:
                return {
                    "takeprofit_price": round(price * (1 - tp_pct / 100), 2),
                    "takeprofit_pct": round(tp_pct, 2),
                }

    def check_trailing_stop(self, position: dict, current_price: float) -> dict:
        """检查追踪止损。

        盈利 > trailing_start 后启动。
        - 多头: 最高价回落 trailing_distance% 触发。
        - 空头: 最低价反弹 trailing_distance% 触发。

        Args:
            position: 持仓信息字典。
            current_price: 当前价格。

        Returns:
            {triggered: bool, reason: str}
        """
        try:
            if not position or current_price <= 0:
                return {"triggered": False, "reason": "无效参数"}

            side = position.get("side", "")
            entry_price = position.get("entry_price", 0)
            leverage = position.get("leverage", 1)

            if entry_price <= 0:
                return {"triggered": False, "reason": "入场价无效"}

            # 计算当前盈利百分比（含杠杆）
            if side == "long":
                pnl_pct = (current_price - entry_price) / entry_price * leverage * 100
            else:
                pnl_pct = (entry_price - current_price) / entry_price * leverage * 100

            # 盈利未达到启动阈值
            if pnl_pct < self.trailing_start * 100:
                return {"triggered": False, "reason": f"盈利{pnl_pct:.1f}%未达启动线{self.trailing_start*100:.0f}%"}

            # 检查追踪止损
            if side == "long":
                highest = position.get("highest_price", entry_price)
                trailing_sl_price = highest * (1 - self.trailing_distance)
                if current_price <= trailing_sl_price and trailing_sl_price > entry_price:
                    return {
                        "triggered": True,
                        "reason": (
                            f"多头追踪止损触发 | "
                            f"最高${highest:,.2f} → 当前${current_price:,.2f} "
                            f"(回落{(1 - current_price/highest)*100:.1f}%)"
                        ),
                    }
            elif side == "short":
                lowest = position.get("lowest_price", entry_price)
                trailing_sl_price = lowest * (1 + self.trailing_distance)
                if current_price >= trailing_sl_price and trailing_sl_price < entry_price:
                    return {
                        "triggered": True,
                        "reason": (
                            f"空头追踪止损触发 | "
                            f"最低${lowest:,.2f} → 当前${current_price:,.2f} "
                            f"(反弹{(current_price/lowest - 1)*100:.1f}%)"
                        ),
                    }

            return {"triggered": False, "reason": "追踪止损未触发"}
        except Exception as e:
            log.error(f"检查追踪止损失败: {e}")
            return {"triggered": False, "reason": f"检查异常: {e}"}

    def check_risk_limits(self, state: dict) -> dict:
        """检查风控限额。

        - 日亏损是否超限
        - 周亏损是否超限
        - 总回撤是否超限
        - 冷却期是否结束
        - 最大持仓数

        Args:
            state: 系统状态字典，需包含 trade_history, positions 等。

        Returns:
            {allowed: bool, reason: str, limits: dict}
        """
        try:
            limits: dict = {
                "daily_loss_pct": 0.0,
                "weekly_loss_pct": 0.0,
                "max_drawdown_pct": 0.0,
                "in_cooldown": False,
                "position_count": 0,
            }

            trade_history = state.get("trade_history", [])
            positions = state.get("positions", {})
            now = datetime.now()

            # 当前持仓数
            pos_count = len([p for p in positions.values() if p is not None])
            limits["position_count"] = pos_count
            if pos_count >= self.max_positions:
                return {
                    "allowed": False,
                    "reason": f"已达最大持仓数: {pos_count}/{self.max_positions}",
                    "limits": limits,
                }

            # 如果没有交易历史，允许交易
            if not trade_history:
                return {"allowed": True, "reason": "风控检查通过", "limits": limits}

            # 日亏损检查
            today_trades = [
                t for t in trade_history
                if self._parse_time(t.get("exit_time", "")) >= now - timedelta(days=1)
            ]
            if today_trades:
                daily_pnl = sum(t.get("pnl_pct", 0) for t in today_trades)
                limits["daily_loss_pct"] = abs(daily_pnl) / 100
                if daily_pnl < 0 and abs(daily_pnl) / 100 >= self.max_daily_loss:
                    return {
                        "allowed": False,
                        "reason": f"日亏损超限: {daily_pnl:.2f}% >= {self.max_daily_loss*100:.0f}%",
                        "limits": limits,
                    }

            # 周亏损检查
            week_trades = [
                t for t in trade_history
                if self._parse_time(t.get("exit_time", "")) >= now - timedelta(weeks=1)
            ]
            if week_trades:
                weekly_pnl = sum(t.get("pnl_pct", 0) for t in week_trades)
                limits["weekly_loss_pct"] = abs(weekly_pnl) / 100
                if weekly_pnl < 0 and abs(weekly_pnl) / 100 >= self.max_weekly_loss:
                    return {
                        "allowed": False,
                        "reason": f"周亏损超限: {weekly_pnl:.2f}% >= {self.max_weekly_loss*100:.0f}%",
                        "limits": limits,
                    }

            # 总回撤检查（简化：累计亏损）
            total_pnl = sum(t.get("pnl_pct", 0) for t in trade_history)
            if total_pnl < 0:
                limits["max_drawdown_pct"] = abs(total_pnl) / 100
                if abs(total_pnl) / 100 >= self.max_drawdown:
                    return {
                        "allowed": False,
                        "reason": f"总回撤超限: {total_pnl:.2f}% >= {self.max_drawdown*100:.0f}%",
                        "limits": limits,
                    }

            # 冷却期检查
            if self.cooldown_minutes > 0 and trade_history:
                last_trade = trade_history[-1]
                exit_time = self._parse_time(last_trade.get("exit_time", ""))
                if exit_time:
                    elapsed_minutes = (now - exit_time).total_seconds() / 60
                    if (
                        last_trade.get("pnl_pct", 0) < 0
                        and elapsed_minutes < self.cooldown_minutes
                    ):
                        limits["in_cooldown"] = True
                        return {
                            "allowed": False,
                            "reason": (
                                f"亏损冷却期: 距上次亏损 {elapsed_minutes:.0f} 分钟，"
                                f"需等待 {self.cooldown_minutes} 分钟"
                            ),
                            "limits": limits,
                        }

            return {"allowed": True, "reason": "风控检查通过", "limits": limits}
        except Exception as e:
            log.error(f"风控限额检查失败: {e}")
            # 出错时保守返回允许，避免完全阻塞
            return {"allowed": True, "reason": f"风控检查异常: {e}", "limits": {}}

    def update_trailing_state(
        self, position: dict, current_price: float
    ) -> dict:
        """更新追踪止损状态（最高/最低价）。

        Args:
            position: 持仓信息字典。
            current_price: 当前价格。

        Returns:
            更新后的 position dict。
        """
        try:
            if not position or current_price <= 0:
                return position

            updated = dict(position)
            side = updated.get("side", "")

            if side == "long":
                highest = updated.get("highest_price", current_price)
                updated["highest_price"] = max(highest, current_price)
            elif side == "short":
                lowest = updated.get("lowest_price", current_price)
                updated["lowest_price"] = min(lowest, current_price)

            return updated
        except Exception as e:
            log.error(f"更新追踪止损状态失败: {e}")
            return position

    @staticmethod
    def _parse_time(time_str: str) -> datetime:
        """安全解析时间字符串。"""
        if not time_str:
            return datetime.min
        try:
            # 处理多种格式
            for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
                try:
                    return datetime.strptime(time_str, fmt)
                except ValueError:
                    continue
            return datetime.min
        except Exception:
            return datetime.min
