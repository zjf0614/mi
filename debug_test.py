"""Debug: test chat endpoint thoroughly"""
import urllib.request, json, sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

BASE = 'http://localhost:8000'

print('=== Test 1: Simple chat ===')
req = urllib.request.Request(f'{BASE}/api/chat',
    data=json.dumps({
        'message': 'say hello',
        'model': 'deepseek-chat'
    }).encode(),
    headers={'Content-Type': 'application/json'})
try:
    r = urllib.request.urlopen(req, timeout=30)
    full = ''
    for line in r:
        line = line.decode('utf-8', errors='replace').strip()
        if line.startswith('data: '):
            d = json.loads(line[6:])
            print(f'  type={d["type"]}', end='')
            if d['type'] == 'text':
                full += d['content']
                print(f' content="{d["content"][:50]}"')
            elif d['type'] == 'error':
                print(f' ERROR: {d["content"]}')
            elif d['type'] == 'done':
                print(f' id={d.get("conversation_id")}')
            else:
                print()
    print(f'  Full reply: {full[:100]}')
except Exception as e:
    print(f'  EXCEPTION: {e}')
