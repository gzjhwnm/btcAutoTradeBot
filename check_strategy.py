import ast
with open(r'C:\btcTradeAuto\user_data\strategies\BtcTripleStrategy.py', 'r', encoding='utf-8') as f:
    try:
        ast.parse(f.read())
        print('OK: no syntax errors')
    except SyntaxError as e:
        print(f'ERROR: {e}')
