from functools import cache

from langchain_openai import ChatOpenAI
import requests

from src.utils.config import MODEL_TEMPERATURE, OPENAI_MODEL, TAVILY_API_KEY, TAVILY_MAX_RESULTS


@cache
def get_llm():
    return ChatOpenAI(model=OPENAI_MODEL, temperature=MODEL_TEMPERATURE, timeout=90, max_retries=2)


def tavily_search(query: str):
    response = requests.post(
        "https://api.tavily.com/search",
        headers={"Authorization": f"Bearer {TAVILY_API_KEY}"},
        json={"query": query, "max_results": TAVILY_MAX_RESULTS, "search_depth": "basic"},
        timeout=(5, 30),
    )
    response.raise_for_status()
    return response.json()["results"]
