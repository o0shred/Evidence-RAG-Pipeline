import json
import urllib.parse
import urllib.request
from data_pipeline.ingest import process_batch

target_titles = [
    # Core campus & festivals
    "Vellore Institute of Technology",
    "Riviera (festival)",
    "G. Viswanathan",
    
    # Campus location & connectivity
    "Katpadi",
    "Katpadi Junction railway station",
    "Katpadi taluk",
    "Katpadi block",
    
    # City, history & surrounding ecosystem
    "Vellore",
    "Vellore district",
    "Vellore Fort",
    "Vellore Mutiny",
    "Economy of Vellore",
    "List of educational institutions in Vellore",
    "List of people from Vellore",
    "List of tourist attractions in Vellore",
    "Jalakandeswarar Temple, Vellore",
    "Christian Medical College Vellore",
    
    # Notable alumni and student organizations
    "Shubhangi Swaroop",
    "Bindu Madhavi",
    "Papias Malimba Musafiri",
    "Anand Prakash",
    "Sai Sanjay",
    "Gokul Ganesan",
    "Students for the Exploration and Development of Space",
]

headers = {"User-Agent": "WikiMind/1.0 (contact@wikimind.local)"}
articles = []

print(f"Fetching {len(target_titles)} articles related to VIT Vellore campus from Wikipedia...")
for title in target_titles:
    params = urllib.parse.urlencode({
        "action": "query",
        "prop": "extracts",
        "explaintext": "1",
        "titles": title,
        "format": "json"
    })
    url = f"https://en.wikipedia.org/w/api.php?{params}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        pages = data.get("query", {}).get("pages", {})
        for pid, page in pages.items():
            if pid != "-1":
                page_title = page["title"]
                text = page.get("extract", "")
                if text.strip():
                    encoded_title = urllib.parse.quote(page_title.replace(" ", "_"))
                    articles.append({
                        "id": int(pid),
                        "title": page_title,
                        "text": text,
                        "url": f"https://en.wikipedia.org/wiki/{encoded_title}"
                    })
                    print(f"  -> Fetched: {page_title} ({len(text)} characters)")
    except Exception as exc:
        print(f"  -> Error fetching {title}: {exc}")

print(f"\nProcessing and embedding {len(articles)} articles into Qdrant collections...")
chunks = process_batch(articles, skip_ner=True)
print(f"\nSuccess! Ingested {len(articles)} articles and {chunks} hybrid chunks into Qdrant.")
