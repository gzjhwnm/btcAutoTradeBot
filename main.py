"""
BTC AI交易系统 - 模块化版本
启动入口: python main.py [--config config.json] [--strategy trend_follow] [--dry-run]
"""

import asyncio
import argparse
import logging
import sys
from pathlib import Path

# 将项目根目录加入 path
sys.path.insert(0, str(Path(__file__).parent))

from config.settings import AppConfig
from core.engine import Engine


def setup_logging(config: AppConfig) -> None:
    """配置日志系统。

    同时输出到文件和控制台，文件使用 UTF-8 编码。

    Args:
        config: AppConfig 实例。
    """
    log_dir = Path('logs')
    log_dir.mkdir(exist_ok=True)

    # 清除默认 handler
    root_logger = logging.getLogger()
    root_logger.handlers.clear()

    # 设置日志级别
    root_logger.setLevel(getattr(logging, config.log_level.upper(), logging.INFO))

    # 格式
    fmt = logging.Formatter(
        '%(asctime)s [%(name)s] [%(levelname)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    )

    # 文件 handler
    file_handler = logging.FileHandler(
        log_dir / 'trading.log',
        encoding='utf-8',
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(fmt)

    # 控制台 handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, config.log_level.upper(), logging.INFO))
    console_handler.setFormatter(fmt)

    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)


def main() -> None:
    """主入口函数。

    解析命令行参数，加载配置，初始化引擎并启动主循环。
    """
    parser = argparse.ArgumentParser(description='BTC AI Trading System')
    parser.add_argument('--config', default='config.json', help='配置文件路径')
    parser.add_argument('--strategy', default=None, help='策略名称 (trend_follow/mean_reversion/breakout/divergence)')
    parser.add_argument('--dry-run', action='store_true', help='模拟模式')
    parser.add_argument('--no-dry-run', action='store_true', help='实盘模式')
    args = parser.parse_args()

    # 加载配置
    config = AppConfig.load(args.config)

    # 命令行覆盖
    if args.strategy:
        config.strategy.active_strategy = args.strategy
    if args.dry_run:
        config.dry_run = True
    if args.no_dry_run:
        config.dry_run = False

    # 配置日志
    setup_logging(config)
    log = logging.getLogger('main')

    log.info("=" * 60)
    log.info("BTC AI Trading System v2.0")
    log.info(f"策略: {config.strategy.active_strategy}")
    log.info(f"模式: {'🔍 模拟' if config.dry_run else '⚠️ 实盘'}")
    log.info(f"配置文件: {args.config}")
    log.info(f"交易对: {config.exchange.symbol}")
    log.info(f"杠杆: {config.risk.default_leverage}x")
    log.info("=" * 60)

    # 启动引擎
    engine = Engine(config)

    try:
        asyncio.run(engine.run())
    except KeyboardInterrupt:
        log.info("手动停止")
    except Exception as e:
        log.error(f"系统异常: {e}", exc_info=True)


if __name__ == '__main__':
    main()
