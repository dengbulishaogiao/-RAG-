# -RAG-
企业知识库 RAG 问答系统

这是一个企业知识库 RAG 问答系统，在页面左侧可输出知识库文件名称和知识库内容，点击“导入知识库”后，系统会对知识库内容进行切分并存储在Milvus数据库中，在右侧提问框中进行提问能够直接调用者知识库内容进行回答。当有非知识库的问题内容时，会回答不知道。

模型：

回答模型：Deepseek-v4.1-flash

嵌入模型：智源的BGE-m3

数据库：Milvus

数据库可视化：Attu



使用步骤：

1.打开Docker Desktop并连接

2.在/backend/app/.env文件中填入大模型和嵌入模型的base_url和api_key

3.前端运行--npm run dev

4.后端运行--main.py文件
