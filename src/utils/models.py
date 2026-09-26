from langchain_openai import ChatOpenAI
from src.utils.config import OPENAI_MODEL, MODEL_TEMPERATURE

llm = ChatOpenAI(model=OPENAI_MODEL, temperature=MODEL_TEMPERATURE)
