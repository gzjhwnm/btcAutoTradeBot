"""
core.decision_engine - 决策引擎

协调信号生成、风控检查、执行交易。
每次分析周期自动完成数据获取→指标计算→信号生成→风控检查→执行交易的完整流程。
"""

import logging
from datetime import datetime
from typing import Optional

from core.data_feed import DataFeed
from core.executor import Executor
from core.position_manager import PositionManager
from core.risk_manager import RiskManager
from core.signal_generator import SignalGenerator

log = logging.getLogger(__name__)


class DecisionEngine:
    """决策引擎 - 协调信号生成、风控检查、执行交易。"""

    def __init__(
        self,
        config: dict,
        data_feed: DataFeed,
        signal_gen: SignalGenerator,
        risk_mgr: RiskManager,
        executor: Executor,
        pos_mgr: PositionManager,
    ) -> None:
        """初始化决策引擎。

        Args:
            config: 配置字典。
            data_feed: 数据管理中心。
            signal_gen: 信号生成器。
            risk_mgr: 风控管理器。
            executor: 交易执行器。
            pos_mgr: 持仓管理器。
        """
        self.config = config
        self.data_feed = data_feed
        self.signal_gen = signal_gen
        self.risk_mgr = risk_mgr
        self.executor = executor
        self.pos_mgr = pos_mgr

        self.symbol: str = config.get("symbol", "BTC/USDT:USDT")
        self.leverage: int = config.get("leverage", 3)

    async def run_analysis_cycle(self) -> dict:
        """执行一次完整分析周期。

        1. 获取数据
        2. 计算指标
        3. 生成信号
        4. 检查风控
        5. 执行交易

        Returns:
            完整决策报告字典。
        """
        report: dict = {
            "timestamp": datetime.now().isoformat(),
            "cycle": "analysis",
            "success": False,
            "action": None,
        }

        try:
            # ---- Step 1: 获取数据 ----
            log.info("=" * 50)
            log.info("📊 开始分析周期...")

            # 获取多周期数据
            multi_tf = await self.data_feed.get_multi_tf_data()
            report["data_status"] = {tf: "ok" if df is not None and not df.empty else "empty" for tf, df in multi_tf.items()}

            # 获取情绪和宏观数据
            sentiment = await self.data_feed.get_sentiment()
            macro = await self.data_feed.get_macro()
            report["sentiment"] = sentiment
            report["macro"] = macro

            # ---- Step 2: 计算指标 ----
            df_1h = multi_tf.get("1h")
            if df_1h is None or df_1h.empty:
                report["error"] = "1h 数据为空，跳过分析"
                log.warning("1h 数据为空，跳过分析")
                return report

            df_with_indicators = await self.data_feed.get_all_indicators(df_1h)
            report["indicators_count"] = len([c for c in df_with_indicators.columns if c not in ["open", "high", "low", "close", "volume"]])

            # ---- Step 3: 生成信号 ----
            # 技术面评分
            tech_result = self.signal_gen.generate_technical_score(df_with_indicators)
            report["technical"] = tech_result

            # 多周期评分
            multi_tf_result = self.signal_gen.generate_multi_tf_score(multi_tf)
            report["multi_tf"] = multi_tf_result

            # 综合评分
            sentiment_score = sentiment.get("score", 0)
            macro_score = macro.get("score", 0)
            composite = self.signal_gen.generate_composite_score(
                tech_score=tech_result["score"],
                sentiment_score=sentiment_score,
                macro_score=macro_score,
                multi_tf_score=multi_tf_result["score"],
            )
            report["composite"] = composite

            log.info(
                f"📊 综合评分: {composite['total_score']:+.1f} | "
                f"决策: {composite['decision']} | "
                f"信心: {composite['confidence']:.0f}%"
            )

            # ---- Step 4: 检查风控 ----
            state = {
                "trade_history": self.pos_mgr.get_trade_history(),
                "positions": self.pos_mgr.positions,
            }
            risk_check = self.risk_mgr.check_risk_limits(state)
            report["risk_check"] = risk_check

            if not risk_check["allowed"]:
                log.warning(f"⛔ 风控拒绝: {risk_check['reason']}")
                report["action"] = "blocked_by_risk"
                report["success"] = True
                return report

            # ---- Step 5: 检查持仓状态 ----
            current_position = self.pos_mgr.get_position(self.symbol)

            if current_position is not None:
                # 有持仓 → 检查出场条件
                exit_check = self.signal_gen.check_exit_conditions(composite, current_position)
                report["exit_check"] = exit_check

                if exit_check["should_exit"]:
                    log.warning(f"🚨 触发出场: {exit_check['reason']}")
                    # 执行平仓
                    trade = await self._execute_close(current_position, exit_check["reason"])
                    report["action"] = "close"
                    report["trade"] = trade
                    report["success"] = True
                    return report
            else:
                # 无持仓 → 检查入场条件
                entry_check = self.signal_gen.check_entry_conditions(composite, current_position)
                report["entry_check"] = entry_check

                if entry_check["should_enter"]:
                    log.info(f"📈 触发入场: {entry_check['reason']}")
                    # 执行开仓
                    trade = await self._execute_open(
                        side=entry_check["side"],
                        composite=composite,
                        df=df_with_indicators,
                    )
                    report["action"] = "open"
                    report["trade"] = trade
                    report["success"] = True
                    return report

            report["action"] = "hold"
            report["success"] = True
            return report

        except Exception as e:
            log.error(f"❌ 分析周期异常: {e}", exc_info=True)
            report["error"] = str(e)
            return report

    async def check_position_monitor(self) -> Optional[dict]:
        """持仓监控（每分钟调用）。

        - 更新价格
        - 检查止损止盈
        - 检查追踪止损
        - 检查时间止损
        - 检查紧急平仓（情绪急转）

        Returns:
            trade record 如果平仓了，否则 None。
        """
        try:
            position = self.pos_mgr.get_position(self.symbol)
            if position is None:
                return None

            # 获取实时价格
            current_price = await self.data_feed.get_realtime_price()
            if current_price <= 0:
                log.warning("实时价格无效，跳过持仓监控")
                return None

            # 更新价格并检查止损止盈
            update_result = self.pos_mgr.update_price(self.symbol, current_price)

            if update_result.get("action"):
                action = update_result["action"]
                reason = update_result.get("details", "")
                log.warning(f"🚨 持仓触发 {action}: {reason}")

                # 执行平仓
                trade = await self._execute_close(position, reason)
                return trade

            # 检查时间止损
            max_hours = self.config.get("time_stop_hours", 24)
            time_check = self.pos_mgr.check_time_stop(self.symbol, max_hours)
            if time_check.get("should_close"):
                log.warning(f"⏰ {time_check['reason']}")
                trade = await self._execute_close(position, time_check["reason"])
                return trade

            # 检查紧急平仓（情绪急转）
            sentiment = await self.data_feed.get_sentiment()
            if sentiment:
                sentiment_score = sentiment.get("score", 0)
                news_signals = sentiment.get("details", {}).get("news", [])
                # 情绪急剧恶化
                if abs(sentiment_score) >= 7:
                    pos_side = position.get("side", "")
                    if (pos_side == "long" and sentiment_score <= -7) or (
                        pos_side == "short" and sentiment_score >= 7
                    ):
                        reason = f"紧急平仓: 情绪急转 score={sentiment_score:+.1f}"
                        log.warning(f"🚨 {reason}")
                        trade = await self._execute_close(position, reason)
                        return trade

            return None

        except Exception as e:
            log.error(f"持仓监控异常: {e}")
            return None

    async def _execute_open(
        self, side: Optional[str], composite: dict, df
    ) -> dict:
        """执行开仓流程。"""
        if side is None:
            return {"error": "开仓方向为空"}

        try:
            # 获取余额和价格
            balance = await self.executor.get_balance()
            current_price = await self.data_feed.get_realtime_price()
            if balance <= 0 or current_price <= 0:
                return {"error": f"余额或价格无效: balance={balance}, price={current_price}"}

            # 获取 ATR
            atr = float(df.iloc[-1].get("atr", 0)) if hasattr(df, "iloc") and not df.empty else 0

            # 计算仓位
            pos_size = self.risk_mgr.calculate_position_size(
                balance=balance,
                price=current_price,
                atr=atr,
                leverage=self.leverage,
            )

            if pos_size["size_usdt"] <= 0:
                return {"error": "计算仓位为0"}

            # 计算止损止盈
            sl = self.risk_mgr.calculate_stoploss(
                price=current_price, side=side, atr=atr
            )
            tp = self.risk_mgr.calculate_takeprofit(
                price=current_price, side=side, stoploss_pct=sl["stoploss_pct"]
            )

            # 设置杠杆
            await self.executor.set_leverage(self.leverage, self.symbol)

            # 执行开仓
            result = await self.executor.open_position(
                side=side,
                amount=pos_size["size_btc"],
                symbol=self.symbol,
            )

            if not result.get("success"):
                return {"error": f"开仓失败: {result.get('error', '未知')}"}

            # 记录持仓
            fill_price = result.get("price", current_price)
            if fill_price <= 0:
                fill_price = current_price

            # 用实际成交价重新计算止损止盈
            sl_actual = self.risk_mgr.calculate_stoploss(
                price=fill_price, side=side, atr=atr
            )
            tp_actual = self.risk_mgr.calculate_takeprofit(
                price=fill_price, side=side, stoploss_pct=sl_actual["stoploss_pct"]
            )

            position = self.pos_mgr.open_position(
                symbol=self.symbol,
                side=side,
                entry_price=fill_price,
                size_usdt=pos_size["size_usdt"],
                stoploss=sl_actual["stoploss_price"],
                takeprofit=tp_actual["takeprofit_price"],
                leverage=self.leverage,
                order_id=result.get("order_id"),
                dry_run=result.get("dry_run", False),
            )

            # 设置交易所端止损止盈（非模拟模式）
            if not self.executor.is_dry_run():
                await self.executor.set_stoploss(
                    self.symbol, side, sl_actual["stoploss_price"], pos_size["size_btc"]
                )
                await self.executor.set_takeprofit(
                    self.symbol, side, tp_actual["takeprofit_price"], pos_size["size_btc"]
                )

            return {
                "action": "open",
                "side": side,
                "price": fill_price,
                "size_usdt": pos_size["size_usdt"],
                "size_btc": pos_size["size_btc"],
                "stoploss": sl_actual["stoploss_price"],
                "takeprofit": tp_actual["takeprofit_price"],
                "leverage": self.leverage,
                "order_id": result.get("order_id"),
                "dry_run": result.get("dry_run", False),
            }

        except Exception as e:
            log.error(f"执行开仓失败: {e}")
            return {"error": str(e)}

    async def _execute_close(self, position: dict, reason: str) -> dict:
        """执行平仓流程。"""
        try:
            side = position.get("side", "")
            size_usdt = position.get("size_usdt", 0)
            entry_price = position.get("entry_price", 0)

            current_price = await self.data_feed.get_realtime_price()
            if current_price <= 0:
                return {"error": "当前价格无效"}

            # 计算 BTC 数量
            size_btc = size_usdt / entry_price if entry_price > 0 else 0
            if size_btc <= 0:
                return {"error": "平仓数量为0"}

            # 执行平仓
            result = await self.executor.close_position(
                side=side,
                amount=size_btc,
                symbol=self.symbol,
            )

            fill_price = result.get("price", current_price)
            if fill_price <= 0:
                fill_price = current_price

            # 记录平仓
            trade = self.pos_mgr.close_position(
                symbol=self.symbol,
                exit_price=fill_price,
                reason=reason,
            )

            # 撤销相关挂单
            if not self.executor.is_dry_run():
                await self.executor.cancel_all_orders(self.symbol)

            return trade

        except Exception as e:
            log.error(f"执行平仓失败: {e}")
            return {"error": str(e)}

    def generate_report(self, decision: dict) -> str:
        """生成可读的交易报告。

        Args:
            decision: 决策结果字典（由 run_analysis_cycle 返回）。

        Returns:
            格式化的报告字符串。
        """
        try:
            lines: list[str] = []
            lines.append("=" * 60)
            lines.append(f"  BTC 交易决策报告")
            lines.append(f"  时间: {decision.get('timestamp', 'N/A')}")
            lines.append("=" * 60)

            # 综合评分
            composite = decision.get("composite", {})
            if composite:
                lines.append(f"\n📊 综合评分: {composite.get('total_score', 0):+.1f}")
                lines.append(f"   决策: {composite.get('decision', 'N/A')}")
                lines.append(f"   信心度: {composite.get('confidence', 0):.0f}%")

                components = composite.get("components", {})
                lines.append(f"   技术面: {components.get('tech_score', 0):+.1f}")
                lines.append(f"   多周期: {components.get('multi_tf_score', 0):+.1f}")
                lines.append(f"   情绪面: {components.get('sentiment_score', 0):+.1f}")
                lines.append(f"   宏观面: {components.get('macro_score', 0):+.1f}")

            # 技术指标信号
            tech = decision.get("technical", {})
            if tech:
                lines.append(f"\n📈 技术面信号:")
                for sig in tech.get("signals", []):
                    lines.append(f"   • {sig}")

            # 多周期详情
            multi_tf = decision.get("multi_tf", {})
            if multi_tf:
                lines.append(f"\n🔄 多周期共振: {multi_tf.get('score', 0):+.1f}")
                for sig in multi_tf.get("signals", []):
                    lines.append(f"   • {sig}")

            # 风控
            risk = decision.get("risk_check", {})
            if risk:
                status = "✅ 通过" if risk.get("allowed") else "⛔ 拒绝"
                lines.append(f"\n🛡️ 风控检查: {status}")
                if risk.get("reason"):
                    lines.append(f"   {risk['reason']}")

            # 执行动作
            action = decision.get("action")
            if action == "open":
                trade = decision.get("trade", {})
                lines.append(f"\n🟢 执行开仓:")
                lines.append(f"   方向: {trade.get('side', 'N/A')}")
                lines.append(f"   价格: ${trade.get('price', 0):,.2f}")
                lines.append(f"   仓位: {trade.get('size_usdt', 0):.2f} USDT")
                lines.append(f"   杠杆: {trade.get('leverage', 1)}x")
                lines.append(f"   止损: ${trade.get('stoploss', 0):,.2f}")
                lines.append(f"   止盈: ${trade.get('takeprofit', 0):,.2f}")
            elif action == "close":
                trade = decision.get("trade", {})
                lines.append(f"\n🔴 执行平仓:")
                lines.append(f"   原因: {trade.get('reason', 'N/A')}")
                lines.append(f"   盈亏: {trade.get('pnl_pct', 0):+.2f}%")
            elif action == "hold":
                lines.append(f"\n⏸️ 观望 — 无交易信号")
            elif action == "blocked_by_risk":
                lines.append(f"\n⛔ 风控拦截 — 不执行交易")

            # 统计
            stats = self.pos_mgr.get_statistics()
            if stats and stats.get("total_trades", 0) > 0:
                lines.append(f"\n📋 交易统计:")
                lines.append(f"   总交易: {stats['total_trades']} | "
                             f"胜率: {stats['win_rate']:.0f}%")
                lines.append(f"   总盈亏: {stats['total_pnl_pct']:+.2f}%")

            lines.append("=" * 60)
            return "\n".join(lines)

        except Exception as e:
            log.error(f"生成报告失败: {e}")
            return f"报告生成失败: {e}"
