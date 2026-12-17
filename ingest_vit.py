import json
import urllib.parse
import urllib.request
from data_pipeline.ingest import process_batch

titles = [
    "Vellore Institute of Technology",
    "VIT-AP University",
    "VIT Bhopal University",
    "G. Viswanathan",
    "Vellore",
]

articles = []
headers = {"User-Agent": "WikiMind/1.0 (contact@wikimind.local)"}

print("Fetching articles from Wikipedia API...")
for t in titles:
    params = urllib.parse.urlencode({
        "action": "query",
        "prop": "extracts",
        "explaintext": "1",
        "titles": t,
        "format": "json"
    })
    url = f"https://en.wikipedia.org/w/api.php?{params}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    
    pages = data.get("query", {}).get("pages", {})
    for pid, page in pages.items():
        if pid != "-1":
            title = page["title"]
            text = page.get("extract", "")
            encoded_title = urllib.parse.quote(title.replace(" ", "_"))
            page_url = f"https://en.wikipedia.org/wiki/{encoded_title}"
            articles.append({
                "id": int(pid),
                "title": title,
                "text": text,
                "url": page_url
            })
            print(f"  -> Fetched: {title} ({len(text)} characters)")

print(f"\nProcessing and embedding {len(articles)} articles into Qdrant...")
chunks = process_batch(articles, skip_ner=True)
print(f"Done! Ingested {len(articles)} articles and {chunks} hybrid chunks into Qdrant.")
