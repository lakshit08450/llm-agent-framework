"""
tools/web_search.py

Web search tool. Uses DuckDuckGo's Instant Answer API as a no-API-key
default so the framework works out of the box.

TODO: For production-quality results, swap in a real search API
(Tavily, Serper, Bing) and pull the key via your KeyStore:

    from core.keystore import KeyStore
    api_key = KeyStore.get("SEARCH_API_KEY")

DuckDuckGo's instant-answer endpoint is deliberately limited (it returns
abstracts/related topics, not full SERPs) — good enough for a framework
demo, not a replacement for a real search backend.
"""

from __future__ import annotations

from typing import Any, Dict, List

import urllib.request
import urllib.parse
import json

from tools.base_tool import ToolDefinition

_DDG_URL = "https://api.duckduckgo.com/"


def _web_search(query: str) -> Dict[str, Any]:
    try:
        params = {"q": query, "format": "json", "no_html": "1", "skip_disambig": "1"}
        url = f"{_DDG_URL}?{urllib.parse.urlencode(params)}"
        with urllib.request.urlopen(url, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        results: List[Dict[str, str]] = []

        if data.get("AbstractText"):
            results.append(
                {
                    "title": data.get("Heading", query),
                    "snippet": data["AbstractText"],
                    "url": data.get("AbstractURL", ""),
                }
            )

        for topic in data.get("RelatedTopics", [])[:5]:
            if isinstance(topic, dict) and topic.get("Text"):
                results.append(
                    {
                        "title": topic.get("Text", "")[:80],
                        "snippet": topic.get("Text", ""),
                        "url": topic.get("FirstURL", ""),
                    }
                )

        if not results:
            return {"query": query, "results": [], "note": "No instant results found."}

        return {"query": query, "results": results}
    except Exception as e:
        return {"query": query, "error": f"Web search failed: {e}"}


web_search_tool = ToolDefinition(
    name="web_search",
    description=(
        "Searches the web for a query and returns brief snippets/summaries. "
        "Use for current events or facts not known otherwise."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The search query.",
            }
        },
        "required": ["query"],
    },
    run=_web_search,
)
