"""
fetch_data.py - 通过 CryptoCompare API 获取 BTC/USDT 历史K线数据

由于 WSL 无法直连币安API，通过浏览器中转下载数据。
实际上这里直接用 Python requests 走 CryptoCompare（不走代理也能用）。
"""

import json
import time
import os
import sys
import logging
from datetime import datetime, timezone

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

try:
    import requests
except ImportError:
    log.error("需要 requests 库")
    sys.exit(1)

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
os.makedirs(DATA_DIR, exist_ok=True)


def fetch_cryptocompare_hourly(symbol: str = 'BTC', quote: str = 'USDT',
                                days: int = 180, batch_size: int = 2000) -> list:
    """通过 CryptoCompare 获取小时级K线数据。

    Args:
        symbol: 币种
        quote: 计价货币
        days: 回溯天数
        batch_size: 每次请求数据条数（最大2000）

    Returns:
        list of dict with keys: time, open, high, low, close, volumefrom, volumeto
    """
    now = int(datetime.now(timezone.utc).timestamp())
    all_data = []

    # 计算需要的批次数
    total_hours = days * 24
    batches_needed = (total_hours // batch_size) + 1

    log.info(f"开始获取 {symbol}/{quote} {days}天 小时K线数据...")
    log.info(f"预计需要 {batches_needed} 次请求")

    for batch_idx in range(batches_needed):
        to_ts = now - (batch_idx * batch_size * 3600)
        limit = min(batch_size, batch_size if batch_idx == 0 else batch_size)

        url = 'https://min-api.cryptocompare.com/data/v2/histohour'
        params = {
            'fsym': symbol,
            'tsym': quote,
            'limit': batch_size,
            'toTs': to_ts,
        }

        try:
            resp = requests.get(url, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()

            if data.get('Response') != 'Success':
                log.error(f"API错误: {data.get('Message', 'Unknown')}")
                break

            batch = data['Data']['Data']
            if not batch:
                log.info(f"第 {batch_idx + 1} 批无数据，停止")
                break

            all_data.extend(batch)
            log.info(f"  批次 {batch_idx + 1}/{batches_needed}: 获取 {len(batch)} 条, "
                     f"时间 {datetime.utcfromtimestamp(batch[0]['time']).strftime('%Y-%m-%d')} ~ "
                     f"{datetime.utcfromtimestamp(batch[-1]['time']).strftime('%Y-%m-%d')}")

            # 如果获取的数据不足 batch_size，说明已经到头了
            if len(batch) < batch_size:
                break

            time.sleep(0.3)  # rate limit

        except Exception as e:
            log.error(f"请求失败 (batch {batch_idx}): {e}")
            break

    # 去重 & 排序
    seen = set()
    unique_data = []
    for item in all_data:
        if item['time'] not in seen:
            seen.add(item['time'])
            unique_data.append(item)

    unique_data.sort(key=lambda x: x['time'])
    log.info(f"总共获取 {len(unique_data)} 条唯一数据")

    return unique_data


def save_to_csv(data: list, filepath: str):
    """保存为CSV文件。"""
    import pandas as pd

    df = pd.DataFrame(data)
    df = df.rename(columns={
        'time': 'timestamp',
        'volumefrom': 'volume',
    })
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s')
    # 只保留需要的列
    df = df[['timestamp', 'open', 'high', 'low', 'close', 'volume']].copy()
    df = df.sort_values('timestamp').reset_index(drop=True)

    df.to_csv(filepath, index=False)
    log.info(f"数据已保存到 {filepath} ({len(df)} 行)")
    return df


def load_from_csv(filepath: str):
    """从CSV文件加载数据。"""
    import pandas as pd
    df = pd.read_csv(filepath, parse_dates=['timestamp'])
    return df


def get_or_fetch(days: int = 180, force_refresh: bool = False) -> 'pd.DataFrame':
    """获取数据，如果本地有缓存则直接加载。

    Args:
        days: 需要的天数
        force_refresh: 是否强制刷新

    Returns:
        DataFrame with columns: timestamp, open, high, low, close, volume
    """
    import pandas as pd

    # 缓存文件名
    cache_file = os.path.join(DATA_DIR, f'BTC_USDT_1h_{days}d.csv')

    if os.path.exists(cache_file) and not force_refresh:
        df = load_from_csv(cache_file)
        # 检查数据是否足够新
        latest = df['timestamp'].max()
        latest_naive = latest.to_pydatetime() if latest.tzinfo else latest
        now_naive = datetime.utcnow()
        age_days = (now_naive - latest_naive).days
        if age_days < 2:
            log.info(f"使用缓存数据: {cache_file} ({len(df)} 行, 最新: {latest})")
            return df
        else:
            log.info(f"缓存数据过期 ({age_days}天前), 重新获取")

    # 获取新数据
    raw_data = fetch_cryptocompare_hourly(days=days)
    if not raw_data:
        raise ValueError("未能获取任何数据")

    df = save_to_csv(raw_data, cache_file)
    return df


if __name__ == '__main__':
    df = get_or_fetch(days=180, force_refresh=True)
    print(f"\n数据预览:")
    print(df.head(3).to_string())
    print(f"...")
    print(df.tail(3).to_string())
    print(f"\n时间范围: {df['timestamp'].iloc[0]} ~ {df['timestamp'].iloc[-1]}")
    print(f"价格范围: ${df['low'].min():.2f} ~ ${df['high'].max():.2f}")
