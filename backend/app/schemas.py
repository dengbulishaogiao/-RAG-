from pydantic import BaseModel,Field

# 定义接口入参
class IngestRequest(BaseModel):
    """文档入库请求"""
    source : str = Field(description="来源文件名",default="")
    content : str = Field(description="文档正文",default="")

class ChatRequest(BaseModel):
    """问答请求"""
    question : str = Field(description="用户问题",min_length=1,max_length=2000)
    top_k : int =Field(description="召回片段数量",default=4,ge=1,le=20) # ge和le是取值最小值和最大值
    score_threshold : float =Field(description="相似度阈值",default=0.30,ge=0,le=0.9)