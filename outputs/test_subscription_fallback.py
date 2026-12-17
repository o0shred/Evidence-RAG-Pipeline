import json,time,requests
from pathlib import Path
from dotenv import dotenv_values
h={}
k=dotenv_values('.env').get('API_KEY')
if k: h['X-API-Key']=k
queries=[('fallback','Explain how binary search finds a number in a sorted list.'),('rag','Who founded Vellore Institute of Technology, and in what year? Use one citation such as [1].')]
results=[]
for mode,query in queries:
    start=time.monotonic(); final=None; events=[]
    with requests.post('http://127.0.0.1:8000/chat',json={'query':query},headers=h,stream=True,timeout=180) as r:
        r.raise_for_status()
        event=''
        for line in r.iter_lines(decode_unicode=True):
            if line.startswith('event:'): event=line[6:].strip()
            elif line.startswith('data:'):
                d=json.loads(line[5:].strip()); events.append({'event':event,'data':d})
                if event=='update': print(mode,d['node'],flush=True)
                if event=='final': final=d
                if event=='error': print('ERROR',d,flush=True)
    item={'mode':mode,'query':query,'seconds':round(time.monotonic()-start,2),'response':final,'events':events}
    results.append(item)
    Path('outputs/subscription-fallback-live-test.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print(json.dumps({'mode':mode,'seconds':item['seconds'],'response':final},ensure_ascii=True),flush=True)
assert results[0]['response']['metadata']['fallback_status']=='used'
assert results[0]['response']['sources']==[]
assert results[1]['response']['metadata']['fallback_status']=='not_needed'
assert results[1]['response']['sources']
print('LIVE CHECKS PASSED',flush=True)
