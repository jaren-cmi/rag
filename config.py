"""全局配置与模型（模型只加载一次，避免重复初始化）"""
import os
from openai import OpenAI
from FlagEmbedding import BGEM3FlagModel, FlagReranker

# ---- Milvus ----
MILVUS_URI = os.getenv("MILVUS_URI", "http://localhost:19530")  # 或 "milvus.db" 本地版
COLLECTION = "ald_multimodal"

# ---- 模型 ----
VLM_MODEL = "gpt-4o-mini"       # 图像描述，可换本地 Qwen-VL
LLM_MODEL = "gpt-4o-mini"       # 最终生成
DENSE_DIM = 1024                # BGE-M3 dense 维度

# 全局单例
embed_model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True)
reranker = FlagReranker("BAAI/bge-reranker-v2-m3", use_fp16=True)  # 重排序模型
vlm_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
llm_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def embed_texts(texts):
    """返回 (dense_list, sparse_list)"""
    out = embed_model.encode(texts, return_dense=True, return_sparse=True)
    dense = out["dense_vecs"].tolist()
    sparse = [dict(d) for d in out["lexical_weights"]]
    return dense, sparse
