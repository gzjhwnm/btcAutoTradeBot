import os
os.environ['HTTPS_PROXY'] = 'http://127.0.0.1:7890'
os.environ['HTTP_PROXY'] = 'http://127.0.0.1:7890'

import asyncio
import ccxt.async_support as ccxt

async def test():
    exchange = ccxt.binance({
        'enableRateLimit': True,
        'options': {'defaultType': 'future'},
        'aiohttp_proxy': 'http://127.0.0.1:7890',
    })
    try:
        r = await exchange.fetch_ticker('BTC/USDT')
        print(f"BTC price: {r['last']}")
    except Exception as e:
        print(f"FAIL: {e}")
    finally:
        await exchange.close()

asyncio.run(test())
