import json, urllib.parse, urllib.request
from pathlib import Path
from data_pipeline.ingest import process_batch

titles=['Vellore Institute of Technology','VIT-AP University','VIT Bhopal University','G. Viswanathan','Riviera (festival)']
articles=[]
for title in titles:
    params=urllib.parse.urlencode({'action':'query','prop':'extracts|info|revisions','explaintext':1,'inprop':'url','rvprop':'ids|timestamp','redirects':1,'titles':title,'format':'json'})
    req=urllib.request.Request('https://en.wikipedia.org/w/api.php?'+params,headers={'User-Agent':'WikiMind/1.0 (educational RAG indexing)'})
    with urllib.request.urlopen(req,timeout=60) as resp:
        data=json.load(resp)
    for page in data['query']['pages'].values():
        if 'missing' in page or not page.get('extract','').strip():
            raise RuntimeError('Missing article: '+title)
        articles.append({'id':page['pageid'],'title':page['title'],'text':page['extract'],'url':page['fullurl'],'wikipedia_revision':page.get('revisions',[])})
        print('Fetched:',page['title'],len(page['extract']),'characters',flush=True)
Path('outputs/vit-source-articles.json').write_text(json.dumps(articles,indent=2,ensure_ascii=False),encoding='utf-8')
chunks=process_batch(articles,skip_ner=True)
print('INGESTED',len(articles),'articles;',chunks,'hybrid chunks',flush=True)
