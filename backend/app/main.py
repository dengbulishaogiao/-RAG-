import json

from fastapi import FastAPI
import uvicorn
from starlette.responses import StreamingResponse

from app.config import settings
from app.milvus_store import get_store
from app.schemas import IngestRequest,ChatRequest
from app.rag import ingest_text,answer_stream

app=FastAPI()

# 构建event-stream返回单元
def see(event,data):
    # 包装返回格式
    pyload = json.dumps(data,ensure_ascii=False)
    return f"event: {event}\ndata:{pyload}\n\n"

@app.get("/api/health")
def health():
    milvus_ok=False
    milvus_rows=None

    try:
        store = get_store()
        milvus_ok=True
        milvus_rows=store.get_count()

    except Exception as e:
        print("Milvus 连接失败：%s",e)

    return {
        "llm_model":settings.LLM_MODEL,
        "embedding_model":settings.EMBEDDING_MODEL,
        "embedding_dim":settings.EMBEDDING_DIM,
        "milvus_ok":milvus_ok,
        "milvus_rows":milvus_rows
    }

@app.post("/api/ingest")
def ingest(req:IngestRequest):
    # print(req.content)
    # print(req.source)
    if not req.content.strip():
        return {"ok":False,"message":"文档内容为空"}

    if not req.source.strip():
        return {"ok":False,"message":"文档名为空"}

    # 文档入库
    count = ingest_text(req.content,req.source)
    return {"ok":True,"chunks":count,"messages":f"成功切分并入库{count}个片段"}

@app.post("/api/chat/stream")
def chat_stream(req:ChatRequest):
    def event_gen():
        try:
            hits=[]
            for item in answer_stream(question=req.question, top_k=req.top_k, score_threshold=req.score_threshold):
                if item["type"] == "sources":
                    hits =item["sources"]
                    yield see("sources", {"sources": hits})
                elif item["type"] == "token":
                    yield see("token", {"content": item['content']})
            yield see("done", {"finish_reason": "stop", "sources": hits})
        except Exception as e:
            yield see("error", {"message": str(e)})

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
    )

if __name__ == "__main__":
    uvicorn.run(app,host="0.0.0.0",port=8080)