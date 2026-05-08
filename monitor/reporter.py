"""
monitor.reporter - 报告生成器

生成决策报告、日报、周报等文本报告，
用于日志记录和飞书/Telegram 消息推送。
"""

import logging
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

log = logging.getLogger(__name__)


class Reporter:
    """报告生成器。

    生成各类交易报告:
    - 决策报告: 每次分析周期的完整决策信息
    - 日报: 每日交易汇总
    - 周报: 每周交易汇总

    Attributes:
        pos_mgr: 持仓管理器实例。
        risk_mgr: 风控管理器实例。
    """

    def __init__(self, pos_mgr: Any, risk_mgr: Any) -> None:
        """初始化报告生成器。

        Args:
            pos_mgr: PositionManager 实例。
            risk_mgr: RiskManager 实例。
        """
        self.pos_mgr = pos_mgr
        self.risk_mgr = risk_mgr

    # ------------------------------------------------------------------
    # 决策报告
    # ------------------------------------------------------------------

    def generate_decision_report(self, decision: Dict[str, Any]) -> str:
        """生成决策报告。

        包含: 价格、评分、决策、信号详情、持仓状态、交易统计。

        Args:
            decision: 决策引擎输出的决策字典，包含:
                - 'price': float
                - 'score': float
                - 'action': str
                - 'signal_details': dict
                - 'timestamp': str

        Returns:
            Markdown 格式的报告字符串。
        """
        now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        lines: List[str] = []
        lines.append(f"## 📊 决策报告 | {now}")
        lines.append("---")

        # ---- 价格和评分 ----
        price = decision.get('price', 0)
        score = decision.get('score', 0)
        action = decision.get('action', 'hold')
        action_emoji = {'buy': '🟢 买入', 'sell': '🔴 卖出', 'hold': '⏸️ 持有', 'close': '🔒 平仓'}.get(action, f'❓ {action}')

        lines.append(f"**价格**: ${price:,.2f}")
        lines.append(f"**综合评分**: {score:.1f}/10")
        lines.append(f"**决策**: {action_emoji}")

        # ---- 信号详情 ----
        signal_details = decision.get('signal_details', {})
        if signal_details:
            lines.append("")
            lines.append("### 信号详情")
            for key, value in signal_details.items():
                if isinstance(value, float):
                    lines.append(f"- **{key}**: {value:.2f}")
                elif isinstance(value, (list, dict)):
                    lines.append(f"- **{key}**: {value}")
                else:
                    lines.append(f"- **{key}**: {value}")

        # ---- 持仓状态 ----
        lines.append("")
        lines.append("### 持仓状态")
        try:
            positions = getattr(self.pos_mgr, 'positions', {})
            if positions:
                for pos_id, pos in positions.items():
                    side = pos.get('side', '?')
                    entry = pos.get('entry_price', 0)
                    pnl = pos.get('unrealized_pnl', 0)
                    pnl_pct = pos.get('unrealized_pnl_pct', 0)
                    lines.append(
                        f"- {side.upper()} | 入场: ${entry:,.2f} | "
                        f"盈亏: ${pnl:+,.2f} ({pnl_pct:+.2f}%)"
                    )
            else:
                lines.append("- 无持仓")
        except Exception as e:
            lines.append(f"- 获取持仓失败: {e}")

        # ---- 交易统计 ----
        lines.append("")
        lines.append("### 交易统计")
        try:
            history = getattr(self.pos_mgr, 'get_trade_history', lambda: [])()
            if history:
                total_trades = len(history)
                wins = sum(1 for t in history if t.get('pnl', 0) > 0)
                win_rate = wins / total_trades * 100 if total_trades > 0 else 0
                total_pnl = sum(t.get('pnl', 0) for t in history)
                lines.append(f"- 总交易: {total_trades}")
                lines.append(f"- 胜率: {win_rate:.1f}%")
                lines.append(f"- 累计盈亏: ${total_pnl:+,.2f}")
            else:
                lines.append("- 暂无交易记录")
        except Exception as e:
            lines.append(f"- 获取统计失败: {e}")

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # 日报
    # ------------------------------------------------------------------

    def generate_daily_report(self) -> str:
        """生成每日报告。

        包含: 账户变动、今日交易明细、胜率、盈亏比、回撤、当前信号。

        Returns:
            Markdown 格式的日报字符串。
        """
        today = datetime.now()
        today_str = today.strftime('%Y-%m-%d')
        lines: List[str] = []
        lines.append(f"## 📅 每日交易报告 | {today_str}")
        lines.append("---")

        # ---- 今日交易明细 ----
        lines.append("")
        lines.append("### 今日交易明细")
        try:
            history = getattr(self.pos_mgr, 'get_trade_history', lambda: [])()
            today_trades = []
            for t in history:
                close_time = t.get('close_time', '')
                if today_str in str(close_time):
                    today_trades.append(t)

            if today_trades:
                for i, t in enumerate(today_trades, 1):
                    side = t.get('side', '?')
                    pnl = t.get('pnl', 0)
                    entry = t.get('entry_price', 0)
                    exit_price = t.get('exit_price', 0)
                    pnl_pct = t.get('pnl_pct', 0)
                    emoji = '✅' if pnl >= 0 else '❌'
                    lines.append(
                        f"{i}. {emoji} {side.upper()} | "
                        f"${entry:,.2f} → ${exit_price:,.2f} | "
                        f"${pnl:+,.2f} ({pnl_pct:+.2f}%)"
                    )
            else:
                lines.append("- 今日无交易")
        except Exception as e:
            lines.append(f"- 获取交易记录失败: {e}")

        # ---- 统计摘要 ----
        lines.append("")
        lines.append("### 统计摘要")
        try:
            history = getattr(self.pos_mgr, 'get_trade_history', lambda: [])()
            if history:
                total = len(history)
                wins = sum(1 for t in history if t.get('pnl', 0) > 0)
                losses = sum(1 for t in history if t.get('pnl', 0) < 0)
                win_rate = wins / total * 100 if total > 0 else 0

                # 盈亏比
                avg_win = 0
                avg_loss = 0
                if wins > 0:
                    avg_win = sum(t['pnl'] for t in history if t.get('pnl', 0) > 0) / wins
                if losses > 0:
                    avg_loss = abs(sum(t['pnl'] for t in history if t.get('pnl', 0) < 0) / losses)
                profit_factor = avg_win / avg_loss if avg_loss > 0 else float('inf')

                total_pnl = sum(t.get('pnl', 0) for t in history)

                lines.append(f"- 总交易: {total} | 胜: {wins} | 负: {losses}")
                lines.append(f"- 胜率: {win_rate:.1f}%")
                lines.append(f"- 平均盈利: ${avg_win:,.2f} | 平均亏损: ${avg_loss:,.2f}")
                lines.append(f"- 盈亏比: {profit_factor:.2f}")
                lines.append(f"- 累计盈亏: ${total_pnl:+,.2f}")
            else:
                lines.append("- 暂无统计数据")
        except Exception as e:
            lines.append(f"- 统计计算失败: {e}")

        # ---- 当前持仓 ----
        lines.append("")
        lines.append("### 当前持仓")
        try:
            positions = getattr(self.pos_mgr, 'positions', {})
            if positions:
                for pos_id, pos in positions.items():
                    side = pos.get('side', '?')
                    entry = pos.get('entry_price', 0)
                    pnl = pos.get('unrealized_pnl', 0)
                    lines.append(
                        f"- {side.upper()} | 入场: ${entry:,.2f} | "
                        f"浮动盈亏: ${pnl:+,.2f}"
                    )
            else:
                lines.append("- 无持仓")
        except Exception as e:
            lines.append(f"- 获取持仓失败: {e}")

        # ---- 风控状态 ----
        lines.append("")
        lines.append("### 风控状态")
        try:
            if self.risk_mgr:
                state = {
                    "trade_history": getattr(self.pos_mgr, 'get_trade_history', lambda: [])(),
                    "positions": getattr(self.pos_mgr, 'positions', {}),
                }
                risk_check = self.risk_mgr.check_risk_limits(state)
                lines.append(f"- 风控状态: {'✅ 正常' if risk_check.get('allowed', True) else '🚫 限制'}")
                if not risk_check.get('allowed', True):
                    lines.append(f"- 限制原因: {risk_check.get('reason', '')}")
        except Exception as e:
            lines.append(f"- 风控检查失败: {e}")

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # 周报
    # ------------------------------------------------------------------

    def generate_weekly_report(self) -> str:
        """生成每周报告。

        包含: 本周交易明细、周统计、与上周对比。

        Returns:
            Markdown 格式的周报字符串。
        """
        now = datetime.now()
        week_start = (now - timedelta(days=now.weekday())).strftime('%Y-%m-%d')
        week_end = now.strftime('%Y-%m-%d')

        lines: List[str] = []
        lines.append(f"## 📆 每周交易报告 | {week_start} ~ {week_end}")
        lines.append("---")

        # ---- 本周交易明细 ----
        lines.append("")
        lines.append("### 本周交易明细")
        try:
            history = getattr(self.pos_mgr, 'get_trade_history', lambda: [])()
            week_trades = []
            for t in history:
                close_time = str(t.get('close_time', ''))
                if close_time >= week_start:
                    week_trades.append(t)

            if week_trades:
                for i, t in enumerate(week_trades, 1):
                    side = t.get('side', '?')
                    pnl = t.get('pnl', 0)
                    entry = t.get('entry_price', 0)
                    exit_price = t.get('exit_price', 0)
                    emoji = '✅' if pnl >= 0 else '❌'
                    lines.append(
                        f"{i}. {emoji} {side.upper()} | "
                        f"${entry:,.2f} → ${exit_price:,.2f} | ${pnl:+,.2f}"
                    )
            else:
                lines.append("- 本周无交易")
        except Exception as e:
            lines.append(f"- 获取交易记录失败: {e}")

        # ---- 周统计 ----
        lines.append("")
        lines.append("### 周统计")
        try:
            history = getattr(self.pos_mgr, 'get_trade_history', lambda: [])()
            if history:
                total = len(history)
                wins = sum(1 for t in history if t.get('pnl', 0) > 0)
                win_rate = wins / total * 100 if total > 0 else 0
                total_pnl = sum(t.get('pnl', 0) for t in history)
                max_win = max((t.get('pnl', 0) for t in history), default=0)
                max_loss = min((t.get('pnl', 0) for t in history), default=0)

                lines.append(f"- 总交易: {total}")
                lines.append(f"- 胜率: {win_rate:.1f}%")
                lines.append(f"- 累计盈亏: ${total_pnl:+,.2f}")
                lines.append(f"- 最大单笔盈利: ${max_win:+,.2f}")
                lines.append(f"- 最大单笔亏损: ${max_loss:+,.2f}")
            else:
                lines.append("- 暂无统计数据")
        except Exception as e:
            lines.append(f"- 统计计算失败: {e}")

        # ---- 持仓状态 ----
        lines.append("")
        lines.append("### 当前持仓")
        try:
            positions = getattr(self.pos_mgr, 'positions', {})
            if positions:
                for pos_id, pos in positions.items():
                    side = pos.get('side', '?')
                    entry = pos.get('entry_price', 0)
                    pnl = pos.get('unrealized_pnl', 0)
                    lines.append(
                        f"- {side.upper()} | 入场: ${entry:,.2f} | "
                        f"浮动盈亏: ${pnl:+,.2f}"
                    )
            else:
                lines.append("- 无持仓")
        except Exception as e:
            lines.append(f"- 获取持仓失败: {e}")

        return "\n".join(lines)
