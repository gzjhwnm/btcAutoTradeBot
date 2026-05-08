"""
core.position_manager - 持仓管理器

追踪止盈、阶梯止盈、持仓状态。
管理所有持仓的生命周期，记录交易历史和统计数据。
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

from core.risk_manager import RiskManager

log = logging.getLogger(__name__)


class PositionManager:
    """持仓管理 - 追踪止盈、阶梯止盈、持仓状态。"""

    def __init__(self, risk_manager: RiskManager) -> None:
        """初始化持仓管理器。

        Args:
            risk_manager: 风控管理器实例，用于止损止盈检查。
        """
        self.risk: RiskManager = risk_manager
        self.positions: dict[str, Optional[dict]] = {}
        self.trade_history: list[dict] = []

        # 追踪累计 PnL（用于回撤计算）
        self._cumulative_pnl: float = 0.0
        self._peak_pnl: float = 0.0

    def has_position(self, symbol: str = "BTC/USDT:USDT") -> bool:
        """是否有持仓。

        Args:
            symbol: 交易对。

        Returns:
            True 表示有持仓。
        """
        pos = self.positions.get(symbol)
        return pos is not None

    def get_position(self, symbol: str = "BTC/USDT:USDT") -> Optional[dict]:
        """获取当前持仓。

        Args:
            symbol: 交易对。

        Returns:
            持仓字典，无持仓时返回 None。
        """
        return self.positions.get(symbol)

    def open_position(
        self,
        symbol: str,
        side: str,
        entry_price: float,
        size_usdt: float,
        stoploss: float,
        takeprofit: float,
        leverage: int,
        **kwargs,
    ) -> dict:
        """记录开仓。

        Args:
            symbol: 交易对。
            side: 'long' 或 'short'。
            entry_price: 入场价格。
            size_usdt: 仓位大小 (USDT)。
            stoploss: 止损价格。
            takeprofit: 止盈价格。
            leverage: 杠杆倍数。
            **kwargs: 额外信息（如 order_id, dry_run 等）。

        Returns:
            position dict:
            {symbol, side, entry_price, size, stoploss, takeprofit,
             entry_time, leverage, highest_price, lowest_price}
        """
        try:
            position = {
                "symbol": symbol,
                "side": side,
                "entry_price": entry_price,
                "size": size_usdt,
                "stoploss": stoploss,
                "takeprofit": takeprofit,
                "entry_time": datetime.now().isoformat(),
                "leverage": leverage,
                "highest_price": entry_price,
                "lowest_price": entry_price,
                **kwargs,
            }
            self.positions[symbol] = position

            emoji = "🟢" if side == "long" else "🔴"
            log.info(
                f"{emoji} 记录开仓 | {side} | ${entry_price:,.2f} | "
                f"{size_usdt:.2f} USDT | {leverage}x | "
                f"SL: ${stoploss:,.2f} | TP: ${takeprofit:,.2f}"
            )
            return position
        except Exception as e:
            log.error(f"记录开仓失败: {e}")
            return {}

    def close_position(
        self, symbol: str, exit_price: float, reason: str = "manual"
    ) -> dict:
        """记录平仓。

        计算盈亏，返回 trade record。

        Args:
            symbol: 交易对。
            exit_price: 出场价格。
            reason: 平仓原因。

        Returns:
            {entry_time, exit_time, side, entry, exit, pnl_pct, reason}
        """
        try:
            position = self.positions.get(symbol)
            if position is None:
                log.warning(f"无 {symbol} 持仓可平仓")
                return {}

            side = position.get("side", "")
            entry_price = position.get("entry_price", 0)
            leverage = position.get("leverage", 1)

            if entry_price <= 0:
                log.error(f"入场价无效: {entry_price}")
                return {}

            # 计算盈亏（含杠杆）
            if side == "long":
                pnl_pct = (exit_price - entry_price) / entry_price * leverage * 100
            else:
                pnl_pct = (entry_price - exit_price) / entry_price * leverage * 100

            trade = {
                "entry_time": position.get("entry_time", ""),
                "exit_time": datetime.now().isoformat(),
                "side": side,
                "entry": entry_price,
                "exit": exit_price,
                "pnl_pct": round(pnl_pct, 2),
                "reason": reason,
                "size_usdt": position.get("size", 0),
                "leverage": leverage,
            }

            self.trade_history.append(trade)
            self.positions[symbol] = None

            # 更新累计 PnL
            self._cumulative_pnl += pnl_pct
            self._peak_pnl = max(self._peak_pnl, self._cumulative_pnl)

            emoji = "🟢" if side == "long" else "🔴"
            result_emoji = "✅" if pnl_pct > 0 else "❌"
            log.info(
                f"{emoji} 平仓: {reason} | {result_emoji} "
                f"入场${entry_price:,.2f} → 出场${exit_price:,.2f} | "
                f"收益: {pnl_pct:+.2f}%"
            )
            return trade
        except Exception as e:
            log.error(f"记录平仓失败: {e}")
            return {}

    def update_price(self, symbol: str, current_price: float) -> dict:
        """更新价格，检查止损止盈。

        Args:
            symbol: 交易对。
            current_price: 当前价格。

        Returns:
            {action: None|'stoploss'|'takeprofit'|'trailing_stop', pnl_pct, details}
        """
        try:
            position = self.positions.get(symbol)
            if position is None or current_price <= 0:
                return {"action": None, "pnl_pct": 0.0, "details": "无持仓或价格无效"}

            side = position.get("side", "")
            entry_price = position.get("entry_price", 0)
            leverage = position.get("leverage", 1)

            if entry_price <= 0:
                return {"action": None, "pnl_pct": 0.0, "details": "入场价无效"}

            # 计算浮动盈亏
            if side == "long":
                pnl_pct = (current_price - entry_price) / entry_price * leverage * 100
            else:
                pnl_pct = (entry_price - current_price) / entry_price * leverage * 100

            # 更新追踪止损状态（最高/最低价）
            updated = self.risk.update_trailing_state(position, current_price)
            self.positions[symbol] = updated

            # 检查追踪止损
            trailing = self.risk.check_trailing_stop(updated, current_price)
            if trailing.get("triggered"):
                return {
                    "action": "trailing_stop",
                    "pnl_pct": round(pnl_pct, 2),
                    "details": trailing.get("reason", ""),
                }

            # 检查固定止损止盈
            stoploss = updated.get("stoploss", 0)
            takeprofit = updated.get("takeprofit", 0)

            if side == "long":
                if stoploss > 0 and current_price <= stoploss:
                    return {
                        "action": "stoploss",
                        "pnl_pct": round(pnl_pct, 2),
                        "details": f"触发止损 | 价格${current_price:,.2f} <= ${stoploss:,.2f}",
                    }
                if takeprofit > 0 and current_price >= takeprofit:
                    return {
                        "action": "takeprofit",
                        "pnl_pct": round(pnl_pct, 2),
                        "details": f"触发止盈 | 价格${current_price:,.2f} >= ${takeprofit:,.2f}",
                    }
            elif side == "short":
                if stoploss > 0 and current_price >= stoploss:
                    return {
                        "action": "stoploss",
                        "pnl_pct": round(pnl_pct, 2),
                        "details": f"触发止损 | 价格${current_price:,.2f} >= ${stoploss:,.2f}",
                    }
                if takeprofit > 0 and current_price <= takeprofit:
                    return {
                        "action": "takeprofit",
                        "pnl_pct": round(pnl_pct, 2),
                        "details": f"触发止盈 | 价格${current_price:,.2f} <= ${takeprofit:,.2f}",
                    }

            return {
                "action": None,
                "pnl_pct": round(pnl_pct, 2),
                "details": "持仓正常",
            }
        except Exception as e:
            log.error(f"更新价格失败: {e}")
            return {"action": None, "pnl_pct": 0.0, "details": f"更新异常: {e}"}

    def check_time_stop(
        self, symbol: str, max_hours: float = 24
    ) -> dict:
        """时间止损: 持仓超过 max_hours 且浮盈 < 1% 则建议平仓。

        Args:
            symbol: 交易对。
            max_hours: 最大持仓时间（小时）。

        Returns:
            {should_close: bool, reason: str, holding_hours: float}
        """
        try:
            position = self.positions.get(symbol)
            if position is None:
                return {"should_close": False, "reason": "无持仓", "holding_hours": 0}

            entry_time_str = position.get("entry_time", "")
            if not entry_time_str:
                return {"should_close": False, "reason": "无入场时间", "holding_hours": 0}

            entry_time = datetime.fromisoformat(entry_time_str)
            now = datetime.now()
            holding_hours = (now - entry_time).total_seconds() / 3600

            if holding_hours >= max_hours:
                entry_price = position.get("entry_price", 0)
                current_price = position.get("highest_price", entry_price)  # 近似
                leverage = position.get("leverage", 1)

                if entry_price > 0:
                    side = position.get("side", "long")
                    if side == "long":
                        pnl = (current_price - entry_price) / entry_price * leverage * 100
                    else:
                        pnl = (entry_price - current_price) / entry_price * leverage * 100

                    if pnl < 1.0:
                        return {
                            "should_close": True,
                            "reason": (
                                f"时间止损: 持仓{holding_hours:.1f}小时(>{max_hours}h)，"
                                f"浮盈仅{pnl:+.1f}%"
                            ),
                            "holding_hours": round(holding_hours, 1),
                        }

            return {
                "should_close": False,
                "reason": f"持仓{holding_hours:.1f}小时",
                "holding_hours": round(holding_hours, 1),
            }
        except Exception as e:
            log.error(f"时间止损检查失败: {e}")
            return {"should_close": False, "reason": f"检查异常: {e}", "holding_hours": 0}

    def get_trade_history(self) -> list[dict]:
        """获取交易历史。"""
        return list(self.trade_history)

    def get_statistics(self) -> dict:
        """获取统计数据。

        Returns:
            {total_trades, wins, losses, win_rate, avg_profit, avg_loss,
             profit_factor, max_drawdown, total_pnl_pct}
        """
        try:
            if not self.trade_history:
                return {
                    "total_trades": 0,
                    "wins": 0,
                    "losses": 0,
                    "win_rate": 0.0,
                    "avg_profit": 0.0,
                    "avg_loss": 0.0,
                    "profit_factor": 0.0,
                    "max_drawdown": 0.0,
                    "total_pnl_pct": 0.0,
                }

            total = len(self.trade_history)
            wins = [t for t in self.trade_history if t.get("pnl_pct", 0) > 0]
            losses = [t for t in self.trade_history if t.get("pnl_pct", 0) <= 0]

            win_rate = len(wins) / total * 100 if total > 0 else 0
            avg_profit = (
                sum(t["pnl_pct"] for t in wins) / len(wins) if wins else 0
            )
            avg_loss = (
                sum(t["pnl_pct"] for t in losses) / len(losses) if losses else 0
            )

            # 盈亏比
            total_profit = sum(t["pnl_pct"] for t in wins)
            total_loss = abs(sum(t["pnl_pct"] for t in losses))
            profit_factor = total_profit / total_loss if total_loss > 0 else float("inf")

            # 最大回撤
            cumulative = 0.0
            peak = 0.0
            max_dd = 0.0
            for t in self.trade_history:
                cumulative += t.get("pnl_pct", 0)
                peak = max(peak, cumulative)
                dd = peak - cumulative
                max_dd = max(max_dd, dd)

            total_pnl = sum(t.get("pnl_pct", 0) for t in self.trade_history)

            return {
                "total_trades": total,
                "wins": len(wins),
                "losses": len(losses),
                "win_rate": round(win_rate, 1),
                "avg_profit": round(avg_profit, 2),
                "avg_loss": round(avg_loss, 2),
                "profit_factor": round(profit_factor, 2),
                "max_drawdown": round(max_dd, 2),
                "total_pnl_pct": round(total_pnl, 2),
            }
        except Exception as e:
            log.error(f"获取统计数据失败: {e}")
            return {
                "total_trades": 0,
                "wins": 0,
                "losses": 0,
                "win_rate": 0.0,
                "avg_profit": 0.0,
                "avg_loss": 0.0,
                "profit_factor": 0.0,
                "max_drawdown": 0.0,
                "total_pnl_pct": 0.0,
            }

    def save_state(self, filepath: str) -> None:
        """保存状态到 JSON 文件。

        Args:
            filepath: 文件路径。
        """
        try:
            state = {
                "positions": self.positions,
                "trade_history": self.trade_history,
                "cumulative_pnl": self._cumulative_pnl,
                "peak_pnl": self._peak_pnl,
                "saved_at": datetime.now().isoformat(),
            }
            path = Path(filepath)
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(state, f, ensure_ascii=False, indent=2, default=str)
            log.debug(f"状态已保存到 {filepath}")
        except Exception as e:
            log.error(f"保存状态失败: {e}")

    def load_state(self, filepath: str) -> None:
        """从 JSON 文件加载状态。

        Args:
            filepath: 文件路径。
        """
        try:
            path = Path(filepath)
            if not path.exists():
                log.warning(f"状态文件不存在: {filepath}")
                return

            with open(path, "r", encoding="utf-8") as f:
                state = json.load(f)

            self.positions = state.get("positions", {})
            self.trade_history = state.get("trade_history", [])
            self._cumulative_pnl = state.get("cumulative_pnl", 0.0)
            self._peak_pnl = state.get("peak_pnl", 0.0)

            log.info(
                f"状态已从 {filepath} 加载 | "
                f"交易历史: {len(self.trade_history)} 笔"
            )
        except Exception as e:
            log.error(f"加载状态失败: {e}")
