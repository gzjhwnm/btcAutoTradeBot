"""
config.settings - 统一配置管理

提供基于 dataclass 的配置管理，支持：
- 从 JSON 文件加载（深度合并，缺失字段用默认值）
- 保存为 JSON
- 兼容旧版 config.json / trading_config.json 格式
- 命令行参数覆盖
"""

import json
import logging
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any, Dict

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 子配置 dataclass
# ---------------------------------------------------------------------------

@dataclass
class ExchangeConfig:
    """交易所配置。"""
    api_key: str = ''
    api_secret: str = ''
    proxy: str = 'http://127.0.0.1:7890'
    exchange_name: str = 'binance'
    symbol: str = 'BTC/USDT:USDT'
    symbol_spot: str = 'BTC/USDT'


@dataclass
class RiskConfig:
    """风控参数配置。"""
    max_loss_per_trade: float = 0.02       # 单笔最大亏损 2%
    max_daily_loss: float = 0.05           # 日最大亏损 5%
    max_weekly_loss: float = 0.10          # 周最大亏损 10%
    max_drawdown: float = 0.15             # 最大回撤 15%
    max_leverage: int = 5
    max_positions: int = 2
    default_leverage: int = 5
    max_position_pct: float = 0.8          # 最多用 80% 资金
    cooldown_minutes: int = 60             # 亏损后冷却
    trailing_start_pct: float = 0.02       # 2% 启动追踪
    trailing_distance_pct: float = 0.01    # 1% 追踪距离
    default_stoploss_pct: float = 0.035    # 默认止损 3.5%
    default_takeprofit_pct: float = 0.105  # 默认止盈 10.5% (3:1)
    time_stop_hours: int = 24              # 时间止损 24h
    slippage_tolerance: float = 0.001      # 滑点容忍 0.1%


@dataclass
class SignalConfig:
    """信号生成配置。"""
    signal_threshold: float = 8.0           # 开仓信号门槛
    signal_reversal_threshold: float = 5.0  # 平仓信号门槛
    emergency_threshold: float = 7.0        # 紧急平仓门槛
    tech_weight: float = 2.0
    sentiment_weight: float = 1.0
    macro_weight: float = 0.5
    multi_tf_weight: float = 1.5


@dataclass
class StrategyConfig:
    """策略配置。"""
    active_strategy: str = 'trend_follow'  # 当前激活的策略
    check_interval_minutes: int = 30       # 决策间隔
    data_interval_seconds: int = 15        # 数据采集间隔
    monitor_interval_seconds: int = 60     # 监控间隔
    timeframes: list = field(default_factory=lambda: ['15m', '1h', '4h'])
    kline_limit: int = 200


@dataclass
class MonitorConfig:
    """监控告警配置。"""
    feishu_webhook: str = ''
    telegram_token: str = ''
    telegram_chat_id: str = ''
    report_daily: bool = True
    report_hour: int = 23                  # 每天 23 点发日报
    alert_on_trade: bool = True
    alert_on_error: bool = True


# ---------------------------------------------------------------------------
# 旧配置字段 → 新配置字段映射表
# ---------------------------------------------------------------------------

# trading_config.json 旧字段映射（扁平结构）
_TRADING_CONFIG_MAP: Dict[str, tuple] = {
    # (target_section, target_field)
    'api_key':        ('exchange', 'api_key'),
    'api_secret':     ('exchange', 'api_secret'),
    'proxy':          ('exchange', 'proxy'),
    'leverage':       ('risk', 'default_leverage'),
    'max_position_pct': ('risk', 'max_position_pct'),
    'dry_run':        (None, 'dry_run'),
    'signal_threshold': ('signal', 'signal_threshold'),
    'max_open_positions': ('risk', 'max_positions'),
    'default_stoploss_pct': ('risk', 'default_stoploss_pct'),
    'default_takeprofit_pct': ('risk', 'default_takeprofit_pct'),
    'check_interval_minutes': ('strategy', 'check_interval_minutes'),
}

# config.json (freqtrade 格式) 旧字段映射（嵌套结构）
_FREQTRADE_CONFIG_MAP: Dict[str, tuple] = {
    'dry_run':        (None, 'dry_run'),
    'dry_run_wallet': ('exchange', 'dry_run_wallet'),  # 存到 exchange 备用
    'max_open_trades': ('risk', 'max_positions'),
    'tradable_balance_ratio': ('risk', 'max_position_pct'),
    'stake_currency': ('exchange', 'stake_currency'),
    'bot_name':       (None, 'bot_name'),
}


# ---------------------------------------------------------------------------
# AppConfig
# ---------------------------------------------------------------------------

@dataclass
class AppConfig:
    """应用全局配置。"""

    exchange: ExchangeConfig = field(default_factory=ExchangeConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    signal: SignalConfig = field(default_factory=SignalConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    monitor: MonitorConfig = field(default_factory=MonitorConfig)
    dry_run: bool = True
    log_level: str = 'INFO'
    state_file: str = 'trading_state.json'

    # ------------------------------------------------------------------
    # 序列化
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """将配置转为普通 dict（深度序列化 dataclass）。"""
        def _convert(obj: Any) -> Any:
            if is_dataclass(obj) and not isinstance(obj, type):
                return {k: _convert(v) for k, v in asdict(obj).items()}
            if isinstance(obj, (list, tuple)):
                return [_convert(v) for v in obj]
            return obj
        return _convert(self)

    def save(self, path: str = 'config.json') -> None:
        """保存配置到 JSON 文件。

        Args:
            path: 输出文件路径。
        """
        try:
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, 'w', encoding='utf-8') as f:
                json.dump(self.to_dict(), f, ensure_ascii=False, indent=4)
            log.info(f"配置已保存到 {path}")
        except Exception as e:
            log.error(f"保存配置失败: {e}")

    # ------------------------------------------------------------------
    # 加载
    # ------------------------------------------------------------------

    @classmethod
    def load(cls, path: str = 'config.json') -> 'AppConfig':
        """从 JSON 文件加载配置，缺失字段用默认值（深度合并）。

        支持两种旧格式自动识别：
        - trading_config.json: 扁平结构，字段如 api_key, leverage 等
        - config.json (freqtrade 格式): 嵌套结构，含 exchange, telegram 等

        Args:
            path: 配置文件路径。

        Returns:
            AppConfig 实例。
        """
        cfg = cls()  # 默认配置

        p = Path(path)
        if not p.exists():
            log.warning(f"配置文件不存在: {path}，使用默认配置")
            return cfg

        try:
            with open(p, 'r', encoding='utf-8') as f:
                raw: dict = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            log.error(f"读取配置文件失败: {e}，使用默认配置")
            return cfg

        # 判断配置文件格式并选择映射表
        if _is_freqtrade_format(raw):
            _apply_freqtrade_mapping(cfg, raw)
            log.info(f"配置加载完成 (freqtrade 格式): {path}")
        else:
            _apply_flat_mapping(cfg, raw)
            # 同时检查是否有嵌套的 exchange / risk / signal 等新格式字段
            _apply_nested_override(cfg, raw)
            log.info(f"配置加载完成 (trading_config 格式): {path}")

        return cfg


# ---------------------------------------------------------------------------
# 内部辅助函数
# ---------------------------------------------------------------------------

def _is_freqtrade_format(raw: dict) -> bool:
    """判断是否为 freqtrade 风格配置。"""
    return 'exchange' in raw and isinstance(raw.get('exchange'), dict)


def _apply_flat_mapping(cfg: AppConfig, raw: dict) -> None:
    """将扁平结构旧字段映射到新 dataclass。"""
    sections = {
        'exchange': cfg.exchange,
        'risk': cfg.risk,
        'signal': cfg.signal,
        'strategy': cfg.strategy,
        'monitor': cfg.monitor,
    }

    for old_key, (section, new_key) in _TRADING_CONFIG_MAP.items():
        if old_key not in raw:
            continue
        value = raw[old_key]
        if section is None:
            # 顶层字段
            setattr(cfg, new_key, value)
        elif section in sections:
            setattr(sections[section], new_key, value)


def _apply_freqtrade_mapping(cfg: AppConfig, raw: dict) -> None:
    """将 freqtrade 格式配置映射到新 dataclass。"""
    sections = {
        'exchange': cfg.exchange,
        'risk': cfg.risk,
        'signal': cfg.signal,
        'strategy': cfg.strategy,
        'monitor': cfg.monitor,
    }

    # 顶层字段映射
    for old_key, (section, new_key) in _FREQTRADE_CONFIG_MAP.items():
        if old_key not in raw:
            continue
        value = raw[old_key]
        if section is None:
            setattr(cfg, new_key, value)
        elif section in sections:
            setattr(sections[section], new_key, value)

    # exchange 子配置
    ex = raw.get('exchange', {})
    if isinstance(ex, dict):
        if 'name' in ex:
            cfg.exchange.exchange_name = ex['name']
        if 'key' in ex:
            cfg.exchange.api_key = ex['key']
        if 'secret' in ex:
            cfg.exchange.api_secret = ex['secret']
        # 代理设置可能在 ccxt_async_config 中
        ccxt_async = ex.get('ccxt_async_config', {})
        if isinstance(ccxt_async, dict) and 'aiohttp_proxy' in ccxt_async:
            cfg.exchange.proxy = ccxt_async['aiohttp_proxy']
        # 交易对
        whitelist = ex.get('pair_whitelist', [])
        if isinstance(whitelist, list) and whitelist:
            cfg.exchange.symbol = whitelist[0]

    # telegram 子配置 → monitor
    tg = raw.get('telegram', {})
    if isinstance(tg, dict):
        if 'token' in tg:
            cfg.monitor.telegram_token = tg['token']
        if 'chat_id' in tg:
            cfg.monitor.telegram_chat_id = str(tg['chat_id'])


def _apply_nested_override(cfg: AppConfig, raw: dict) -> None:
    """如果 JSON 中有新的嵌套结构（exchange / risk / signal 等），覆盖对应字段。"""
    sections = {
        'exchange': cfg.exchange,
        'risk': cfg.risk,
        'signal': cfg.signal,
        'strategy': cfg.strategy,
        'monitor': cfg.monitor,
    }

    for section_name, section_obj in sections.items():
        if section_name not in raw:
            continue
        nested = raw[section_name]
        if not isinstance(nested, dict):
            continue
        for key, value in nested.items():
            if hasattr(section_obj, key):
                try:
                    setattr(section_obj, key, value)
                except (TypeError, ValueError):
                    log.debug(f"跳过不兼容的配置项 {section_name}.{key}={value}")
