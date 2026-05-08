"""
monitor.alert - 告警系统

支持飞书 Webhook 和 Telegram Bot 两种告警通道。
提供交易告警、错误告警、日报、信号预警等功能。
"""

import json
import logging
import traceback
from datetime import datetime
from typing import Any, Dict, Optional

import aiohttp

from config.settings import MonitorConfig

log = logging.getLogger(__name__)


class AlertManager:
    """告警管理器。

    统一管理所有告警通道（飞书、Telegram），
    提供分类告警方法。

    Attributes:
        config: 监控配置。
    """

    def __init__(self, config: MonitorConfig) -> None:
        """初始化告警管理器。

        Args:
            config: MonitorConfig 实例。
        """
        self.config = config
        self.logger = logging.getLogger(__name__)

        # 验证配置
        if config.feishu_webhook:
            self.logger.info("飞书告警通道已配置")
        if config.telegram_token and config.telegram_chat_id:
            self.logger.info("Telegram 告警通道已配置")

        if not config.feishu_webhook and not (config.telegram_token and config.telegram_chat_id):
            self.logger.warning("未配置任何告警通道，告警仅写入日志")

    # ------------------------------------------------------------------
    # 飞书 Webhook
    # ------------------------------------------------------------------

    async def send_feishu(self, title: str, content: str) -> bool:
        """发送飞书消息（Webhook 方式）。

        使用飞书自定义卡片消息格式。

        Args:
            title: 消息标题。
            content: 消息正文（支持 Markdown）。

        Returns:
            是否发送成功。
        """
        if not self.config.feishu_webhook:
            self.logger.debug(f"[飞书-跳过] {title}: {content[:100]}")
            return False

        try:
            payload = {
                "msg_type": "interactive",
                "card": {
                    "header": {
                        "title": {
                            "tag": "plain_text",
                            "content": title,
                        },
                        "template": "blue",
                    },
                    "elements": [
                        {
                            "tag": "markdown",
                            "content": content,
                        },
                        {
                            "tag": "note",
                            "elements": [
                                {
                                    "tag": "plain_text",
                                    "content": f"BTC AI Trading | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                                }
                            ],
                        },
                    ],
                },
            }

            async with aiohttp.ClientSession() as session:
                async with session.post(
                    self.config.feishu_webhook,
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=10),
                ) as resp:
                    if resp.status == 200:
                        result = await resp.json()
                        if result.get('code', -1) == 0:
                            self.logger.info(f"飞书消息发送成功: {title}")
                            return True
                        else:
                            self.logger.warning(f"飞书返回错误: {result}")
                            return False
                    else:
                        text = await resp.text()
                        self.logger.warning(f"飞书发送失败 HTTP {resp.status}: {text[:200]}")
                        return False

        except aiohttp.ClientError as e:
            self.logger.error(f"飞书网络错误: {e}")
            return False
        except Exception as e:
            self.logger.error(f"飞书发送异常: {e}")
            return False

    # ------------------------------------------------------------------
    # Telegram Bot
    # ------------------------------------------------------------------

    async def send_telegram(self, message: str) -> bool:
        """发送 Telegram 消息。

        Args:
            message: 消息文本（支持 Markdown）。

        Returns:
            是否发送成功。
        """
        if not self.config.telegram_token or not self.config.telegram_chat_id:
            return False

        try:
            url = (
                f"https://api.telegram.org/bot{self.config.telegram_token}"
                f"/sendMessage"
            )
            payload = {
                "chat_id": self.config.telegram_chat_id,
                "text": message,
                "parse_mode": "Markdown",
            }

            async with aiohttp.ClientSession() as session:
                async with session.post(
                    url,
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=10),
                ) as resp:
                    if resp.status == 200:
                        self.logger.info("Telegram 消息发送成功")
                        return True
                    else:
                        text = await resp.text()
                        self.logger.warning(f"Telegram 发送失败 HTTP {resp.status}: {text[:200]}")
                        return False

        except aiohttp.ClientError as e:
            self.logger.error(f"Telegram 网络错误: {e}")
            return False
        except Exception as e:
            self.logger.error(f"Telegram 发送异常: {e}")
            return False

    # ------------------------------------------------------------------
    # 统一发送
    # ------------------------------------------------------------------

    async def _broadcast(self, title: str, content: str) -> None:
        """向所有已配置的通道广播消息。"""
        if self.config.alert_on_trade:
            await self.send_feishu(title, content)
            await self.send_telegram(f"*{title}*\n\n{content}")

    # ------------------------------------------------------------------
    # 分类告警
    # ------------------------------------------------------------------

    async def send_trade_alert(self, trade: Dict[str, Any]) -> None:
        """交易告警。

        发送开仓/平仓信息到飞书和 Telegram。

        Args:
            trade: 交易信息字典，包含:
                - 'action': 'open' | 'close'
                - 'side': 'long' | 'short'
                - 'price': float
                - 'size': float
                - 'reason': str
                - 'pnl': float (平仓时)
        """
        try:
            action = trade.get('action', 'unknown')
            side = trade.get('side', '')
            price = trade.get('price', 0)
            size = trade.get('size', 0)
            reason = trade.get('reason', '')

            if action == 'open':
                title = f"{'🟢 做多' if side == 'long' else '🔴 做空'} 开仓"
                emoji = '📈' if side == 'long' else '📉'
                content = (
                    f"{emoji} **方向**: {'做多 Long' if side == 'long' else '做空 Short'}\n"
                    f"💰 **价格**: ${price:,.2f}\n"
                    f"📊 **数量**: {size:.4f} BTC\n"
                    f"📝 **原因**: {reason}\n"
                    f"⏰ **时间**: {datetime.now().strftime('%H:%M:%S')}"
                )
            elif action == 'close':
                pnl = trade.get('pnl', 0)
                pnl_emoji = '✅' if pnl >= 0 else '❌'
                title = f"{pnl_emoji} 平仓 {'做多' if side == 'long' else '做空'}"
                content = (
                    f"{pnl_emoji} **盈亏**: ${pnl:+,.2f} ({pnl / abs(price * size) * 100:+.2f}%)\n"
                    f"💰 **价格**: ${price:,.2f}\n"
                    f"📊 **数量**: {size:.4f} BTC\n"
                    f"📝 **原因**: {reason}\n"
                    f"⏰ **时间**: {datetime.now().strftime('%H:%M:%S')}"
                )
            else:
                title = "交易通知"
                content = f"```\n{json.dumps(trade, ensure_ascii=False, indent=2)}\n```"

            await self._broadcast(title, content)

        except Exception as e:
            self.logger.error(f"发送交易告警失败: {e}")

    async def send_error_alert(
        self,
        error: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> None:
        """错误告警。

        Args:
            error: 错误描述。
            context: 附加上下文信息。
        """
        try:
            if not self.config.alert_on_error:
                return

            title = "🚨 系统错误"
            content = f"**错误**: {error}\n"
            if context:
                content += f"**上下文**:\n```\n{json.dumps(context, ensure_ascii=False, indent=2)}\n```"
            content += f"\n⏰ **时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"

            await self.send_feishu(title, content)
            await self.send_telegram(f"*{title}*\n\n{content}")

        except Exception as e:
            self.logger.error(f"发送错误告警失败: {e}")

    async def send_daily_report(self, report: str) -> None:
        """发送日报。

        Args:
            report: 日报内容（Markdown 格式）。
        """
        try:
            title = "📊 每日交易报告"
            await self.send_feishu(title, report)
            await self.send_telegram(f"*{title}*\n\n{report}")
            self.logger.info("日报发送成功")
        except Exception as e:
            self.logger.error(f"发送日报失败: {e}")

    async def send_signal_alert(self, signal: Dict[str, Any]) -> None:
        """信号预警（当评分接近阈值时预警）。

        Args:
            signal: 信号信息字典，包含:
                - 'score': float
                - 'direction': 'long' | 'short' | 'neutral'
                - 'threshold': float
                - 'details': str
        """
        try:
            score = signal.get('score', 0)
            direction = signal.get('direction', 'neutral')
            threshold = signal.get('threshold', 8.0)
            details = signal.get('details', '')

            # 只在评分接近阈值时发送（阈值 -2 以内）
            if score < threshold - 2:
                return

            direction_emoji = {'long': '🟢', 'short': '🔴', 'neutral': '⚪'}.get(direction, '⚪')
            title = f"{direction_emoji} 信号预警 (评分: {score:.1f}/{threshold:.1f})"

            content = (
                f"**评分**: {score:.1f} / {threshold:.1f}\n"
                f"**方向**: {direction}\n"
                f"**距离阈值**: {threshold - score:.1f}\n"
                f"**详情**: {details}\n"
                f"⏰ **时间**: {datetime.now().strftime('%H:%M:%S')}"
            )

            await self._broadcast(title, content)

        except Exception as e:
            self.logger.error(f"发送信号预警失败: {e}")

    async def send_risk_alert(self, risk_info: Dict[str, Any]) -> None:
        """风控告警。

        Args:
            risk_info: 风控信息，包含:
                - 'type': 'daily_loss' | 'drawdown' | 'cooldown' 等
                - 'message': str
                - 'value': float
        """
        try:
            risk_type = risk_info.get('type', 'unknown')
            message = risk_info.get('message', '')
            value = risk_info.get('value', 0)

            title = "⚠️ 风控告警"
            content = (
                f"**类型**: {risk_type}\n"
                f"**消息**: {message}\n"
                f"**数值**: {value}\n"
                f"⏰ **时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
            )

            await self.send_feishu(title, content)
            await self.send_telegram(f"*{title}*\n\n{content}")

        except Exception as e:
            self.logger.error(f"发送风控告警失败: {e}")
