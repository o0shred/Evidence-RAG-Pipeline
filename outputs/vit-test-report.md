# VIT ingestion and prompt verification

Tested against the running POST /chat API on 30 October 2026. All strategy toggles were off; answers were uncached.

## Vector database

The five target articles were absent from both active Qdrant collections before ingestion. Fetched Wikipedia extracts and inserted 5 article records and 117 dense + sparse chunks.

| Article | Article records | Hybrid chunks |
|---|---:|---:|
| Vellore Institute of Technology | 1 | 13 |
| VIT-AP University | 1 | 29 |
| VIT Bhopal University | 1 | 46 |
| G. Viswanathan | 1 | 6 |
| Riviera (festival) | 1 | 23 |

## Five tested prompts

All five final prompts passed the example checks: expected facts present, sources returned, valid numbered citations, and no abstention or API error. All reported retrieval_status=ok and article_discovery_status=ok. This verifies these examples rather than accuracy for every possible question.

### 1. PASS (30.08 seconds)

Who founded Vellore Institute of Technology (VIT), in what year, and what was its original name? Cite the indexed sources.

**Answer:** Vellore Institute of Technology (VIT) was founded by G. Viswanathan in 1984 as Vellore Engineering College [1]. It was later established under Section 3 of the University Grants Commission Act, 1956, and in 2001 it was granted deemed university status [1].

**Sources:** Vellore Institute of Technology, VIT Bhopal University

**API metadata:** attribution=rag_grounded; provenance_score=0.67; cache_hit=False.

### 2. PASS (11.22 seconds)

Where is Vellore Institute of Technology (VIT) located, and in which Indian state? Cite the indexed sources.

**Answer:** Vellore Institute of Technology (VIT) is located in Vellore, Tamil Nadu, India [1]. It also has campuses in Chennai and other locations, including an international campus in Mauritius [1].

**Sources:** Vellore Institute of Technology, VIT Bhopal University

**API metadata:** attribution=parametric_risk; provenance_score=1.0; cache_hit=False.

### 3. PASS (11.14 seconds)

What is Riviera at Vellore Institute of Technology, and in which month is it usually held? Cite the indexed sources.

**Answer:** Riviera is the Annual International Sports and Cultural Carnival of the Vellore Institute of Technology [1]. It is a 4-day event that consists of sports competitions, social and cultural events, and concerts [1]. The festival is usually held in February [2].

**Sources:** Riviera (festival), Vellore Institute of Technology

**API metadata:** attribution=rag_grounded; provenance_score=1.0; cache_hit=False.

### 4. PASS (11.03 seconds)

In which year was VIT-AP University established, and in which city and state is it located? Cite the indexed sources.

**Answer:** VIT-AP University was established in 2017 [1]. It is located in Amaravati, the capital of Andhra Pradesh, India [1].

**Sources:** VIT-AP University

**API metadata:** attribution=rag_grounded; provenance_score=1.0; cache_hit=False.

### 5. PASS (11.01 seconds)

Where is VIT Bhopal University located? Give its locality, district, and state in one sentence, using a single source citation such as [1].

**Answer:** VIT Bhopal University is located in Kothri Kalan, Sehore district, Madhya Pradesh, India [1].

**Sources:** VIT Bhopal University

**API metadata:** attribution=rag_grounded; provenance_score=1.0; cache_hit=False.

## Observations

- The original Bhopal prompt returned an abstention despite retrieving the correct location. Generation used grouped citations such as [1, 2]; the citation verifier recognizes individual [N] references and scored it zero. The revised prompt requests one citation, and passed on retest. No application code or grounding checks were changed. The original failed run is preserved in vit-prompt-results-initial.json.
- The Vellore location answer had correct retrieved facts and provenance_score=1.0, but the separate attribution heuristic labeled it parametric_risk. The other four answers were labeled rag_grounded. This does not establish that every answer came exclusively from retrieved evidence.

## Artifacts

- vit-source-articles.json: Wikipedia text, URL, page ID, and revision metadata.
- vit-index-verification.json: exact per-title counts after ingestion.
- vit-prompt-results.json: final five prompts, answers, sources, metadata, events, and checks.
- test_vit_prompts.py: rerunnable API checks; run from the project root with the project virtual environment.
