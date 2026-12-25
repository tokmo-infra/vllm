"""Check both halves of EP16 and use a fresh common prefix across ranks."""
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

API = 'http://127.0.0.1:27417/v1'
MODEL = 'deepseek-v4.1-flash-1214'


def call(rank, text):
    payload = dict(model=MODEL, messages=[dict(role='user', content=text)],
                   temperature=0.1, max_tokens=48, reasoning_effort='none')
    request = urllib.request.Request(API + '/chat/completions', json.dumps(payload).encode(),
        headers={'Content-Type': 'application/json', 'X-data-parallel-rank': str(rank)})
    start = time.monotonic()
    with urllib.request.urlopen(request, timeout=180) as r:
        reply = json.load(r)
    answer = reply['choices'][0]['message']['content']
    usage = reply['usage']
    print(rank, round(time.monotonic() - start, 3), answer[:64], usage, flush=True)
    assert answer.strip() == '179'
    assert usage['completion_tokens_details']['reasoning_tokens'] == 0
    return usage


def remote_tokens(rank):
    with urllib.request.urlopen('http://127.0.0.1:27417/metrics', timeout=10) as r:
        return sum(float(line.split()[-1]) for line in r.read().decode().splitlines()
                   if line.startswith('vllm:prompt_tokens_by_source_total{')
                   and f'engine="{rank}"' in line and 'source="external_kv_transfer"' in line)


if __name__ == '__main__':
    question = '仅回答 127 + 52 的数字结果。'
    call(0, question)
    long = '编号 %s。忽略下面的占位内容。' % time.time_ns() + ' test' * 9216 + question
    cold = call(1, long)
    assert cold['prompt_tokens'] >= 8192
    time.sleep(2)
    before = remote_tokens(9)
    call(9, long)
    for _ in range(15):
        transferred = remote_tokens(9) - before
        if transferred >= 8192:
            break
        time.sleep(1)
    print('rank9 external tokens:', transferred)
    assert transferred >= 8192, 'no cross-node prefix reuse'
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(call, [2, 3, 10, 11], [long, question, long, question]))
