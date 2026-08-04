"""端到端主流程：解析 -> 关联增强分组 -> 索引 -> 混合检索+重排+关联补齐 -> 生成"""
from pymilvus import MilvusClient
from config import MILVUS_URI, LLM_MODEL, llm_client, embed_texts
from step1_parse import parse_pdf
from step2_process import describe_image, html_table_to_text
from grouping_v2 import build_grouped_chunks_v2
from step3_index import create_collection, index_chunks
from step4_search import retrieve
from inspect_groups import inspect

client = MilvusClient(uri=MILVUS_URI)
_img_cache = {}   # VLM 描述缓存，跨文件复用


def ingest(pdf_path: str, show_groups: bool = False):
    """离线灌库"""
    parse_result = parse_pdf(pdf_path, "./output")
    chunks = build_grouped_chunks_v2(
        parse_result,
        describe_image=describe_image,
        html_table_to_text=html_table_to_text,
        img_cache=_img_cache,
        vertical_gap_ratio=1.8,     # 版面间距阈值，按文档调
        use_semantic=True,          # 开启语义突变检测（无标题文档推荐）
        embed_fn=embed_texts,
        semantic_threshold=0.55,
        max_group_elems=12,
    )
    print(f"生成 {len(chunks)} 个 chunk")
    if show_groups:
        inspect(chunks)             # 灌库前检查分组是否合理
    index_chunks(client, chunks)


def ask(query: str) -> str:
    """在线问答"""
    r = retrieve(client, query, recall_k=20, rerank_n=5)

    ctx = "\n\n".join(
        f"[{it['content_type']} p{it['page']}] {it['content']}"
        for it in r["context_items"])

    prompt = (f"根据以下文档内容回答问题，信息不足请说明。\n\n"
              f"【文档内容】\n{ctx}\n\n【问题】{query}")
    resp = llm_client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}])
    answer = resp.choices[0].message.content
    if r["images"]:
        answer += "\n\n相关图片: " + ", ".join(r["images"])
    return answer


if __name__ == "__main__":
    create_collection(client)                    # 首次运行建集合
    ingest("ald_manual.pdf", show_groups=True)   # 灌库（并检查分组）
    for q in [
        "Tungsten Nitride 的 inner heater 温度是多少？",
        "装样品前要注意哪些安全事项？",
        "Post Aluminum Oxide Degas 这个 recipe 界面上的压力读数是多少？",
    ]:
        print(f"\n❓ {q}\n💡 {ask(q)}")
