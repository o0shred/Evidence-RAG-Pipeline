"""Query Expansion Module.

Implements four distinct query expansion strategies to improve retrieval recall:
1. Multi-Query: Generates semantic reformulations of the original query.
2. HyDE (Hypothetical Document Embeddings): Generates a hypothetical answer paragraph.
3. Step-Back: Abstracts the query to a higher-level foundational question.
4. Decomposition: Breaks a complex multi-part query into atomic sub-questions.
"""

import asyncio
import logging
from typing import List

from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

from backend.models import QueryStrategies

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

MULTI_QUERY_PROMPT = PromptTemplate.from_template(
    "You are an AI language model assistant. Your task is to generate 3 different versions of the given user query to retrieve relevant documents from a vector database.\n"
    "Provide these alternative questions separated by newlines. Do not number them. Do not output JSON. Generate the text directly.\n\n"
    "Original query: {query}\n"
    "Alternative queries:\n"
)

HYDE_PROMPT = PromptTemplate.from_template(
    "You are an expert Wikipedia author. Write a short, factual, hypothetical Wikipedia paragraph that directly answers the user's query.\n"
    "Do not include any introductory remarks. DO NOT output JSON. Do NOT use tools. You must generate the paragraph yourself directly in plain text.\n\n"
    "Query: {query}\n\n"
    "Hypothetical Wikipedia Paragraph:\n"
)

STEP_BACK_PROMPT = PromptTemplate.from_template(
    "You are an expert at world knowledge. Your task is to step back and paraphrase a question to a more generic step-back question.\n"
    "Do not output JSON. Generate the text directly.\n\n"
    "Original question: {query}\n"
    "Step-back question:\n"
)

DECOMPOSITION_PROMPT = PromptTemplate.from_template(
    "Break down the following complex question into 2 to 4 simpler, atomic sub-questions.\n"
    "Output one question per line, with no numbering. Do not output JSON.\n\n"
    "Complex question: {query}\n"
    "Sub-questions:\n"
)


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------


async def _generate_multi_queries(query: str, llm: ChatOpenAI) -> List[str]:
    """Generate multiple semantic reformulations of the query."""
    chain = MULTI_QUERY_PROMPT | llm
    try:
        res = await chain.ainvoke({"query": query})
        content = res.content if hasattr(res, "content") else str(res)
        queries = [q.strip() for q in content.split("\n") if q.strip()]
        return queries[:3]
    except Exception as exc:
        logger.warning("Multi-query expansion failed: %s", exc)
        return []


async def _generate_hyde(query: str, llm: ChatOpenAI) -> List[str]:
    """Generate a hypothetical document embedding string."""
    chain = HYDE_PROMPT | llm
    try:
        res = await chain.ainvoke({"query": query})
        content = res.content if hasattr(res, "content") else str(res)
        # HyDE returns the generated text as the search query
        return [content.strip()] if content.strip() else []
    except Exception as exc:
        logger.warning("HyDE expansion failed: %s", exc)
        return []


async def _generate_step_back(query: str, llm: ChatOpenAI) -> List[str]:
    """Generate a foundational step-back query."""
    chain = STEP_BACK_PROMPT | llm
    try:
        res = await chain.ainvoke({"query": query})
        content = res.content if hasattr(res, "content") else str(res)
        return [content.strip()] if content.strip() else []
    except Exception as exc:
        logger.warning("Step-back expansion failed: %s", exc)
        return []


async def _generate_decomposition(query: str, llm: ChatOpenAI) -> List[str]:
    """Decompose a complex query into atomic sub-questions."""
    chain = DECOMPOSITION_PROMPT | llm
    try:
        res = await chain.ainvoke({"query": query})
        content = res.content if hasattr(res, "content") else str(res)
        queries = [q.strip() for q in content.split("\n") if q.strip()]
        return queries
    except Exception as exc:
        logger.warning("Decomposition expansion failed: %s", exc)
        return []


# ---------------------------------------------------------------------------
# Main Router
# ---------------------------------------------------------------------------


async def expand_query(query: str, strategies: QueryStrategies) -> List[str]:
    """Apply the active query expansion strategies to generate additional search queries.

    Args:
        query: The original user query.
        strategies: Pydantic model defining which strategies are toggled on.

    Returns:
        A list of generated queries, plus the original query as the first item.
    """
    expanded_queries = [query]

    # If no strategies are active, return just the original query
    if not (
        strategies.multi_query
        or strategies.hyde
        or strategies.step_back
        or strategies.decomposition
    ):
        return expanded_queries

    # Imported lazily: backend.agent imports this module at load time.
    from backend.agent import _get_llm

    llm = _get_llm(temperature=0.2, max_tokens=None)

    logger.info("Applying active query expansion strategies...")

    # The strategies are independent LLM calls, so run them concurrently.
    # Each helper catches its own errors and returns [] on failure. Results
    # are merged in a fixed order so the output stays deterministic.
    active = []
    if strategies.multi_query:
        active.append(_generate_multi_queries(query, llm))
    if strategies.hyde:
        active.append(_generate_hyde(query, llm))
    if strategies.step_back:
        active.append(_generate_step_back(query, llm))
    if strategies.decomposition:
        active.append(_generate_decomposition(query, llm))

    for generated in await asyncio.gather(*active):
        expanded_queries.extend(generated)

    # Deduplicate queries while preserving order
    seen = set()
    unique_queries = []
    for q in expanded_queries:
        # Ignore LLM tool-calling hallucinations (e.g. {"name": "search_wikipedia"...})
        if "{" in q and "}" in q and '"name"' in q:
            continue

        q_lower = q.lower()
        if q_lower not in seen:
            seen.add(q_lower)
            unique_queries.append(q)

    logger.info("Generated %d total queries for retrieval.", len(unique_queries))
    return unique_queries
