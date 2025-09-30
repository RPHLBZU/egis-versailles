from typing import List
from langchain_core.documents import Document
from duckduckgo_search import DDGS
from tavily import TavilyClient


class WebRetriever:
    """Simple web retriever using DuckDuckGo search results as lightweight context."""

    def __init__(self, max_results: int = 5, tavily_api_key: str | None = None):
        self.max_results = max_results
        self.tavily = TavilyClient(api_key=tavily_api_key) if tavily_api_key else None

    def search(self, query: str) -> List[Document]:
        docs: List[Document] = []
        # Prefer Tavily if configured
        if self.tavily is not None:
            try:
                res = self.tavily.search(query=query, max_results=self.max_results)
                for item in res.get("results", []):
                    title = item.get("title", "")
                    content = item.get("content", "")
                    url = item.get("url", "")
                    docs.append(Document(page_content=f"{title}\n\n{content}", metadata={"url": url, "retriever_source": "web:tavily"}))
                return docs
            except Exception:
                pass

        # Fallback to DuckDuckGo
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=self.max_results, safesearch="moderate"):  # type: ignore
                title = r.get("title", "")
                snippet = r.get("body", "") or r.get("snippet", "")
                url = r.get("href", "") or r.get("url", "")
                content = f"{title}\n\n{snippet}"
                docs.append(Document(page_content=content, metadata={"url": url, "retriever_source": "web:ddg"}))
        return docs


