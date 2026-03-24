"""
Web Search Tool – uses DuckDuckGo Instant Answer API (free, no key required).
"""

from __future__ import annotations

import httpx
from loguru import logger


async def web_search(query: str, max_results: int = 5) -> str:
    """
    Search the web using DuckDuckGo and return top results.
    """
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(
                "https://api.duckduckgo.com/",
                params={
                    "q": query,
                    "format": "json",
                    "no_redirect": "1",
                    "no_html": "1",
                    "skip_disambig": "1",
                },
                headers={"User-Agent": "DBASystem/1.0"},
            )
            resp.raise_for_status()
            data = resp.json()

        parts: list[str] = []

        # Instant answer
        abstract = data.get("AbstractText", "").strip()
        abstract_url = data.get("AbstractURL", "").strip()
        if abstract:
            parts.append(f"Summary: {abstract}")
            if abstract_url:
                parts.append(f"Source: {abstract_url}")

        # Related topics
        topics = data.get("RelatedTopics", [])
        count = 0
        for topic in topics:
            if count >= max_results:
                break
            if isinstance(topic, dict) and "Text" in topic:
                text = topic["Text"].strip()
                url = topic.get("FirstURL", "").strip()
                if text:
                    entry = f"- {text}"
                    if url:
                        entry += f" ({url})"
                    parts.append(entry)
                    count += 1
            # Handle topic groups
            elif isinstance(topic, dict) and "Topics" in topic:
                for sub in topic["Topics"]:
                    if count >= max_results:
                        break
                    if isinstance(sub, dict) and "Text" in sub:
                        text = sub["Text"].strip()
                        url = sub.get("FirstURL", "").strip()
                        if text:
                            entry = f"- {text}"
                            if url:
                                entry += f" ({url})"
                            parts.append(entry)
                            count += 1

        if not parts:
            return f"No results found for: {query!r}"

        return f"Search results for '{query}':\n" + "\n".join(parts)

    except httpx.HTTPError as exc:
        logger.warning(f"WebSearchTool HTTP error: {exc}")
        return f"Search failed: {exc}"
    except Exception as exc:
        logger.warning(f"WebSearchTool error: {exc}")
        return f"Search failed: {exc}"
