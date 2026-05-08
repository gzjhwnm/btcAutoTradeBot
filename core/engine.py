"""
core.engine - 交易主引擎

管理生命周期和主循环。
双层循环: 数据采集(15s) + 完整决策(30min)。
"""

import asyncio
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

from core.data_feed import DataFeed
from core.decision_engine import DecisionEngine
from core.executor import Executor
from core.position_manager import PositionManager
from core.risk_manager import RiskManager
from core.signal_generator import SignalGenerator

log = logging.getLogger(__name__)


class Engine:
    """交易主引擎 - 管理生命周期和主循环。"""

    def __init__(self, config_path: str = "config.json") -> None:
        """初始化主引擎。

        Args:
            config_path: 配置文件路径。
        """
        self.config_path = config_path
        self.config: dict = {}
        self._running = False

        # 模块实例（延迟初始化）
        self.data_feed: Optional[DataFeed] = None
        self.signal_gen: Optional[SignalGenerator] = None
        self.risk_mgr: Optional[RiskManager] = None
        self.executor: Optional[Executor] = None
        self.pos_mgr: Optional[PositionManager] = None
        self.decision_engine: Optional[DecisionEngine] = None
        self.monitor = None  # from monitor.alert (预留)

        # 循环间隔（秒）
        self.data_tick_interval: int = 15
        self.decision_tick_interval: int = 30 * 60  # 30 分钟
        self.monitor_tick_interval: int = 60  # 1 分钟

        # 上次决策时间
        self._last_decision_time: Optional[datetime] = None

        # 状态文件路径
        self._state_path: str = "state/position_state.json"

    def _load_config(self) -> dict:
        """加载配置文件。"""
        try:
            path = Path(self.config_path)
            if path.exists():
                with open(path, "r", encoding="utf-8") as f:
                    config = json.load(f)
                log.info(f"配置文件加载成功: {self.config_path}")
                return config
            else:
                log.warning(f"配置文件不存在: {self.config_path}，使用默认配置")
                return self._default_config()
        except Exception as e:
            log.error(f"加载配置失败: {e}")
            return self._default_config()

    @staticmethod
    def _default_config() -> dict:
        """返回默认配置。"""
        return {
            "symbol": "BTC/USDT:USDT",
            "leverage": 3,
            "dry_run": True,
            "dry_run_wallet": 1000.0,
            "proxy": "http://127.0.0.1:7890",
            "timeframes": ["15m", "1h", "4h"],
            "kline_limit": 200,
            "signal_threshold": 8,
            "signal_reversal_threshold": 5,
            "time_stop_hours": 24,
            "data_tick_seconds": 15,
            "decision_tick_minutes": 30,
            "exchange": {
                "key": "",
                "secret": "",
            },
            "max_loss_per_trade": 0.02,
            "max_daily_loss": 0.05,
            "max_weekly_loss": 0.10,
            "max_drawdown": 0.15,
            "max_leverage": 5,
            "max_open_positions": 1,
            "cooldown_after_loss_minutes": 60,
            "trailing_start_pct": 0.02,
            "trailing_distance_pct": 0.01,
        }

    def _init_modules(self) -> None:
        """初始化所有模块。"""
        try:
            self.data_feed = DataFeed(self.config)
            self.signal_gen = SignalGenerator(self.config)
            self.risk_mgr = RiskManager(self.config)
            self.executor = Executor(self.config)
            self.pos_mgr = PositionManager(self.risk_mgr)
            self.decision_engine = DecisionEngine(
                config=self.config,
                data_feed=self.data_feed,
                signal_gen=self.signal_gen,
                risk_mgr=self.risk_mgr,
                executor=self.executor,
                pos_mgr=self.pos_mgr,
            )

            # 尝试导入监控模块
            try:
                from monitor.alert import Monitor
                self.monitor = Monitor(self.config)
                log.info("✅ 监控模块加载成功")
            except ImportError:
                log.info("ℹ️ 监控模块未找到，跳过")

            # 读取循环间隔配置
            self.data_tick_interval = self.config.get("data_tick_seconds", 15)
            self.decision_tick_interval = self.config.get("decision_tick_minutes", 30) * 60
            self.monitor_tick_interval = 60

            # 状态文件路径
            self._state_path = self.config.get("state_file", "state/position_state.json")

            # 加载已有状态
            self.pos_mgr.load_state(self._state_path)

            log.info("✅ 所有模块初始化完成")
        except Exception as e:
            log.error(f"模块初始化失败: {e}")
            raise

    async def start(self) -> None:
        """启动引擎。"""
        try:
            # 加载配置
            self.config = self._load_config()

            # 初始化模块
            self._init_modules()

            # 启动数据源和执行器
            if self.data_feed:
                await self.data_feed.start()
            if self.executor:
                await self.executor.start()

            self._running = True
            mode = "🔍 模拟模式" if self.config.get("dry_run", True) else "⚠️ 实盘模式"
            log.info(f"🚀 交易引擎启动 | {mode} | {self.config.get('symbol', 'BTC/USDT:USDT')}")

        except Exception as e:
            log.error(f"引擎启动失败: {e}")
            self._running = False
            raise

    async def stop(self) -> None:
        """停止引擎。"""
        try:
            self._running = False

            # 保存状态
            if self.pos_mgr:
                self.pos_mgr.save_state(self._state_path)
                log.info("持仓状态已保存")

            # 关闭模块
            if self.data_feed:
                await self.data_feed.stop()
            if self.executor:
                await self.executor.stop()

            log.info("🛑 交易引擎已停止")
        except Exception as e:
            log.error(f"引擎停止失败: {e}")

    async def run(self) -> None:
        """主循环。

        双层循环:
        - 数据采集 + 持仓监控: 每 15 秒
        - 完整决策: 每 30 分钟（可配置）
        - 冷却期检查
        - 异常保护
        """
        if not self._running:
            await self.start()

        log.info(
            f"🔄 主循环启动 | 数据tick: {self.data_tick_interval}s | "
            f"决策tick: {self.decision_tick_interval // 60}min"
        )

        # 初始立即执行一次完整决策
        try:
            await self.decision_tick()
        except Exception as e:
            log.error(f"初始决策执行失败: {e}")

        try:
            while self._running:
                # ---- 数据采集 tick ----
                try:
                    await self.data_tick()
                except Exception as e:
                    log.error(f"data_tick 异常: {e}")

                # ---- 持仓监控 tick ----
                try:
                    result = await self.monitor_tick()
                except Exception as e:
                    log.error(f"monitor_tick 异常: {e}")

                # ---- 完整决策 tick ----
                try:
                    await self.decision_tick()
                except Exception as e:
                    log.error(f"decision_tick 异常: {e}")

                # 等待
                await asyncio.sleep(self.data_tick_interval)

        except asyncio.CancelledError:
            log.info("主循环被取消")
        except KeyboardInterrupt:
            log.info("主循环被中断")
        except Exception as e:
            log.error(f"主循环异常退出: {e}", exc_info=True)
        finally:
            await self.stop()

    async def data_tick(self) -> None:
        """数据采集 tick（每 15 秒）。

        获取实时价格，更新缓存。
        """
        try:
            if self.data_feed is None:
                return

            # 获取实时价格
            price = await self.data_feed.get_realtime_price()
            if price > 0:
                log.debug(f"实时价格: ${price:,.2f}")

            # 获取资金费率（低频更新）
            funding = await self.data_feed.get_funding_rate()
            if funding:
                rate = funding.get("rate", 0)
                if rate != 0:
                    log.debug(f"资金费率: {rate:.6f}")

        except Exception as e:
            log.error(f"data_tick 失败: {e}")

    async def decision_tick(self) -> None:
        """决策 tick（每 30 分钟）。

        执行完整的分析周期，仅在间隔到达时执行。
        """
        try:
            if self.decision_engine is None:
                return

            now = datetime.now()

            # 检查是否到达决策时间
            if self._last_decision_time is not None:
                elapsed = (now - self._last_decision_time).total_seconds()
                if elapsed < self.decision_tick_interval:
                    return

            # 检查风控
            if self.risk_mgr and self.pos_mgr:
                state = {
                    "trade_history": self.pos_mgr.get_trade_history(),
                    "positions": self.pos_mgr.positions,
                }
                risk_check = self.risk_mgr.check_risk_limits(state)
                if not risk_check["allowed"]:
                    log.debug(f"风控限制: {risk_check['reason']}")
                    return

            # 执行分析
            log.info(f"⏰ 决策时间到，开始分析...")
            self._last_decision_time = now

            decision = await self.decision_engine.run_analysis_cycle()

            # 生成报告
            if self.decision_engine:
                report = self.decision_engine.generate_report(decision)
                log.info(f"\n{report}")

            # 发送监控通知
            if self.monitor and decision.get("action") in ("open", "close"):
                try:
                    await self.monitor.send_alert(decision)
                except Exception as e:
                    log.error(f"发送监控通知失败: {e}")

        except Exception as e:
            log.error(f"decision_tick 失败: {e}")

    async def monitor_tick(self) -> None:
        """监控 tick（每分钟）。

        检查持仓状态，处理止损止盈。
        """
        try:
            if self.decision_engine is None:
                return

            # 持仓监控
            trade = await self.decision_engine.check_position_monitor()

            if trade is not None:
                log.warning(f"🚨 持仓监控触发平仓: {trade.get('reason', '')}")
                # 保存状态
                if self.pos_mgr:
                    self.pos_mgr.save_state(self._state_path)

        except Exception as e:
            log.error(f"monitor_tick 失败: {e}")
