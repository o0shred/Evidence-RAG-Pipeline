import json,time,requests
from pathlib import Path
from dotenv import dotenv_values
headers={}
key=dotenv_values('.env').get('API_KEY')
if key: headers['X-API-Key']=key
for attempt in range(35):
    try:
        requests.get('http://127.0.0.1:8000/openapi.json',timeout=2).raise_for_status()
        break
    except requests.RequestException:
        time.sleep(1)
else:
    raise RuntimeError('API did not become ready')
queries=[
    'tell me about VIT student culture and avbout viswanathan',
    'Who founded Vellore Institute of Technology and in which year? Cite one indexed source using [1].',
    'Explain how binary search works on a sorted list.',
]
results=[]
for query in queries:
    print('QUERY:',query,flush=True)
    start=time.monotonic(); events=[]; final=None; event=''
    with requests.post('http://127.0.0.1:8000/chat',json={'query':query},headers=headers,stream=True,timeout=200) as response:
        response.raise_for_status()
        for line in response.iter_lines(decode_unicode=True):
            if line.startswith('event:'): event=line[6:].strip()
            elif line.startswith('data:'):
                data=json.loads(line[5:].strip()); events.append({'event':event,'data':data})
                if event=='update': print(data['node'],flush=True)
                if event=='final': final=data
                if event=='error': raise RuntimeError(str(data))
    assert final and final['answer'].strip()
    assert final['metadata']['attribution'] not in ['abstention','retrieval_unavailable']
    assert '**AI fallback' not in final['answer']
    results.append({'query':query,'seconds':round(time.monotonic()-start,2),'response':final,'events':events})
    Path('outputs/vit-fallback-fix-live-test.json').write_text(json.dumps(results,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps({'answer':final['answer'],'metadata':final['metadata']},ensure_ascii=True),flush=True)
assert results[1]['response']['sources']
assert results[2]['response']['metadata']['answer_provider']=='codex_subscription'
print('ALL THREE LIVE CHECKS PASSED',flush=True)
