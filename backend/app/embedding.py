# 向量化处理
from langchain_openai import OpenAIEmbeddings
from app.config import settings

def get_embedding():
    # 创建embedding客户端
    return OpenAIEmbeddings(
        model=settings.EMBEDDING_MODEL,
        api_key=settings.EMBEDDING_API_KEY,
        base_url=settings.EMBEDDING_BASE_URL,
        # dimensions=settings.EMBEDDING_DIM,
        timeout=60.0,
        # model_kwargs={"encoding_format":"float"}, # 向量化数据支持小数
    )

def embed_texts(texts):
    if not texts:
        return []
    client = get_embedding()
    vectors = client.embed_documents(texts)
    # print(vectors)
    # 判断向量化后的数量和维度是否一致
    if len(vectors)!=len(texts):
        raise ValueError(
            f"向量化数量不符合要求：提交 {len(texts)} 条文本，返回 {len(vectors)} 条向量。"
        )

    dim=len(vectors[0])
    if dim!=settings.EMBEDDING_DIM:
        raise ValueError(
            f"Embedding维度不符合要求：模型 {settings.EMBEDDING_MODEL}返回{dim}维"
        )

    return vectors

def embed_query(question):
    return get_embedding().embed_query(question.strip())