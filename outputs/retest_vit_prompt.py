import json,re,time,requests
from pathlib import Path
from dotenv import dotenv_values
TESTS=[
 {'query':'Who founded Vellore Institute of Technology (VIT), in what year, and what was its original name? Cite the indexed sources.','expected':[['Viswanathan'],['1984'],['Vellore Engineering College']]},
 {'query':'Where is Vellore Institute of Technology (VIT) located, and in which Indian state? Cite the indexed sources.','expected':[['Vellore'],['Tamil Nadu']]},
 {'query':'What is Riviera at Vellore Institute of Technology, and in which month is it usually held? Cite the indexed sources.','expected':[['sport'],['cultural'],['February']]},
 {'query':'In which year was VIT-AP University established, and in which city and state is it located? Cite the indexed sources.','expected':[['2017'],['Amaravati'],['Andhra Pradesh']]},
 {'query':'In which locality, district, and state is VIT Bhopal University situated? Cite the indexed sources.','expected':[['Kothri Kalan'],['Sehore'],['Madhya Pradesh']]},
]
headers={}
key=dotenv_values('.env').get('API_KEY')
if key: headers['X-API-Key']=key
results=[]
TESTS=TESTS[-1:]
TESTS[0]['query']='Where is VIT Bhopal University located? Give its locality, district, and state in one sentence, using a single source citation such as [1].'
for i,test in enumerate(TESTS,5):
    print(f'TEST {i}: {test["query"]}',flush=True)
    start=time.monotonic(); events=[]; final=None; error=None
    try:
        with requests.post('http://127.0.0.1:8000/chat',json={'query':test['query'],'strategies':{}},headers=headers,stream=True,timeout=(15,180)) as response:
            response.raise_for_status()
            if 'application/json' in response.headers.get('content-type',''):
                final=response.json()
            else:
                event='message'
                for line in response.iter_lines(decode_unicode=True):
                    if not line: continue
                    if line.startswith('event:'): event=line[6:].strip()
                    elif line.startswith('data:'):
                        data=json.loads(line[5:].strip()); events.append({'event':event,'data':data})
                        if event=='final': final=data
                        if event=='error': error=data
                        print(' ',event,json.dumps(data)[:180] if event!='final' else 'answer received',flush=True)
        final=final or {}
        answer=final.get('answer','')
        fact_checks=[any(term.lower() in answer.lower() for term in group) for group in test['expected']]
        citations=[int(x) for x in re.findall(r'\[(\d+)\]',answer)]
        sources=final.get('sources',[])
        citation_map=final.get('citation_map',{})
        valid_ids={int(k) for k in citation_map if str(k).isdigit()} or set(range(1,len(sources)+1))
        citation_ok=bool(citations) and all(c in valid_ids for c in citations)
        metadata=final.get('metadata',{})
        passed=bool(answer) and all(fact_checks) and citation_ok and bool(sources) and metadata.get('attribution') not in ['abstention','retrieval_unavailable'] and not error
        result={'number':i,'query':test['query'],'passed':passed,'seconds':round(time.monotonic()-start,2),'expected_terms':test['expected'],'fact_checks':fact_checks,'citation_ok':citation_ok,'response':final,'error':error,'events':events}
    except Exception as exc:
        result={'number':i,'query':test['query'],'passed':False,'seconds':round(time.monotonic()-start,2),'error':str(exc),'events':events}
    results.append(result)
    Path('outputs/vit-prompt-retest.json').write_text(json.dumps(results,indent=2,ensure_ascii=False),encoding='utf-8')
    print('RESULT',i,'PASS' if result['passed'] else 'FAIL',result['seconds'],'seconds',flush=True)
    print(result.get('response',{}).get('answer',str(result.get('error'))),flush=True)
print('TOTAL:',sum(x['passed'] for x in results),'/',len(results),'passed',flush=True)
