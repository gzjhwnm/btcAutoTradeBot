import urllib.request
import os
os.environ['HTTPS_PROXY'] = 'http://127.0.0.1:7890'
os.environ['HTTP_PROXY'] = 'http://127.0.0.1:7890'

try:
    r = urllib.request.urlopen('https://api.binance.com/api/v3/ping', timeout=10)
    print(f"OK: {r.status}")
except Exception as e:
    print(f"FAIL: {e}")
