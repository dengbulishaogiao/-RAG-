# 进行文档切分
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.embedding import embed_texts,embed_query
from app.milvus_store import get_store
from langchain_core.prompts import ChatPromptTemplate
from app.llm import stream_chat

CHUNK_SIZE=500
CHUNK_OVERLAP=80

SYSTEM_PROMPT=(
    "你是企业知识库问答助手，服务对象是公司内部员工。\n"
    "严格遵守以下规则：\n"
    "1. 只允许依据<context>中提供的资料回答问题，不得使用资料之外的知识；\n"
    "2. 如果资料不足以回答问题，必须明确回答“知识库中未找到相关内容”，严禁编造；\n"
    "3. 引用资料内容时，在句末用[1]、[2]标注对应的资料编号；\n"
    "4. 回答使用简体中文，条理清晰，能分点就分点。"
)

# 构建提示词模板
PROMPT =    ChatPromptTemplate.from_messages(
    [
        ("system",SYSTEM_PROMPT),
        ('human',"{user_prompt}")
    ]
)

def split_text(text):
    splitter=RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n","\n","。","！","？","；"," ",""]
    )
    return splitter.split_text(text)

def ingest_text(text:str,source:str):
    # 文档切分
    chunks = split_text(text)

    if not chunks:
        return []
    # 文档embedding
    vectors = embed_texts(chunks)

    rows=[
        {
            "vector":v,
            "text":c,
            "source":source,
            "chunk_id":i
        }
        for i,(c,v) in enumerate(zip(chunks,vectors))
    ]

    return get_store().insert_chunks(rows)

def answer_stream(question:str,top_k:int=4,score_threshold:float=0.30):
    """问题 -> 查询向量 -> Milvus 相似度检索"""
    qvec=embed_query(question)
    hits = get_store().search(qvec,top_k=top_k,score_threshold=score_threshold)
    # 这个字典作为生成器的一个输出项返回给调用方,一种常见的流式响应协议设计
    yield {"type":"sources","sources":hits}

    if not hits:
        yield {
            "type":"token",
            "content":"知识库中没有找到与该问题相关的内容，可以换个说法，或者现在左侧导入相关文档"
        }
        return

    # 构建上下文
    blocks=[]
    for i,h in enumerate(hits,start=1):
        block=(
            f"{i} 来源：{h['source']}（第{h['chunk_id']}段，相似度 {h['scores']}）"
            f"{h['text']}"
        )
        blocks.append(block)

    context="\n\n".join(blocks)

    # 构建用户提示词
    user_prompt=(
        f"<context>\n{context or '（本次检索没有找回任何资料）'}\n</context>"
        f"问题：{question}\n\n"
        "请依据上述资料回答"
    )

    messages = PROMPT.format_messages(user_prompt=user_prompt)
    # print(messages)

    for piece in stream_chat(messages):
        yield {"type":"token","content":piece}