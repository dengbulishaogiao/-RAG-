from fastapi.openapi.models import Schema
from pymilvus import MilvusClient, DataType
from app.config import settings

class MilvusStore:
    def __init__(self):
        self.client = MilvusClient(
            url=settings.MILVUS_URL,
        )
        self.collections=settings.MILVUS_COLLECTION
        self.dim=settings.EMBEDDING_DIM
        self.create_collections()

    def create_collections(self):
        if self.client.has_collection(self.collections):
            print("Milvus 集合已经存在！")
            return

        # 如果不存在则创建
        schema=MilvusClient.create_schema(
            auto_id=True, # id自增
        )

        # 添加字段
        schema.add_field("pk",DataType.INT64,is_primary=True)
        schema.add_field("vector",DataType.FLOAT_VECTOR,dim=self.dim)
        schema.add_field("text",DataType.VARCHAR,max_length=65535)
        schema.add_field("source",DataType.VARCHAR,max_length=512)
        schema.add_field("chunk_id",DataType.INT64)
        schema.add_field("embed_model",DataType.VARCHAR,max_length=64)

        # 索引参数
        index_params = self.client.prepare_index_params()
        index_params.add_index(
            field_name="vector"
        )

        # 建表
        self.client.create_collection(
            collection_name=self.collections,
            schema=schema,
            index_params=index_params,
        )

    def get_count(self):
        stats = self.client.get_collection_stats(collection_name=self.collections)
        return int(stats.get("row_count",0))

    def insert_chunks(self,rows):
        if not rows:
            return 0

        # 组装数据
        data=[
            {
                "vector":chunk["vector"],
                "text":chunk["text"][:60000],
                "source":chunk["source"][:500],
                "chunk_id":int(chunk.get("chunk_id",0)),
                "embed_model":settings.EMBEDDING_MODEL[:64]
            } for chunk in rows
        ]

        # 批量写入(异步)
        self.client.insert(collection_name=self.collections, data=data)
        self.client.flush(collection_name=self.collections)
        return len(data)

    def search(self,query_vector,top_k:int=4,score_threshold:float=0.30):
        res = self.client.search(
            collection_name=self.collections,
            data=[query_vector],
            anns_field="vector", #当前查询的字段
            limit=top_k,
            output_fields=["text","source","chunk_id"] #需要返回的内容
        )
        # print(res)
        hits = []
        for hit in res[0]:
            # 获取相似度
            score = float(hit["distance"])
            # 阈值过滤，低于阈值可以当作”没找到“，就不需要调用大模型，这是抑制幻觉的核心
            if score_threshold is not None and score < score_threshold:
                continue

            entity = hit.get("entity",{})
            hits.append({
                "scores":round(score,4),
                "text":entity.get("text",""),
                "source":entity.get("source",""),
                "chunk_id":int(entity.get("chunk_id",0)),
            })

        return hits


def get_store():
    milvus_store=MilvusStore()
    return milvus_store

