# 调用大模型
from langchain_openai import ChatOpenAI
from app.config import settings


def get_llm():
    return ChatOpenAI(
        model=settings.LLM_MODEL,
        api_key=settings.LLM_API_KEY,
        base_url=settings.LLM_BASE_URL,
        temperature=0.2,
    )

def stream_chat(messages):
    llm = get_llm()
    # 调用大模型流式输出
    for chunk in llm.stream(messages):
        content = chunk.content
        if content:
            yield content