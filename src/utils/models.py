from functools import cache

from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch

from src.utils.config import MODEL_TEMPERATURE, OPENAI_MODEL, TAVILY_MAX_RESULTS


@cache
def get_llm():
    return ChatOpenAI(model=OPENAI_MODEL, temperature=MODEL_TEMPERATURE)


@cache
def get_search():
    return TavilySearch(max_results=TAVILY_MAX_RESULTS)
