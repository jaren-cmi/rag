"""Step 4: 混合检索(dense+sparse+RRF) -> Reranker重排 -> 按group补齐关联元素"""
from pymilvus import MilvusClient, AnnSearchRequest, RRFRanker
from config import COLLECTION, embed_texts, reranker


def hybrid_search(client, query, top_k=20, content_type=None):
    """第一路召回：dense + sparse 混合 + RRF"""
    dense, sparse = embed_texts([query])
    expr = f'content_type == "{content_type}"' if content_type else None

    dense_req = AnnSearchRequest(
        data=dense, anns_field="dense",
        param={"metric_type": "COSINE", "params": {"ef": 128}},
        limit=top_k, expr=expr)
    sparse_req = AnnSearchRequest(
        data=sparse, anns_field="sparse",
        param={"metric_type": "IP"}, limit=top_k, expr=expr)

    res = client.hybrid_search(
        COLLECTION, reqs=[dense_req, sparse_req],
        ranker=RRFRanker(k=60), limit=top_k,
        output_fields=["content", "content_type", "group_id", "parent_id",
                       "element_index", "page", "source_file",
                       "image_path", "related_images"])
    return res[0]


def rerank(query, hits, top_n=5):
    """第二步：用 cross-encoder reranker 精排"""
    if not hits:
        return []
    pairs = [[query, h["entity"]["content"][:512]] for h in hits]
    scores = reranker.compute_score(pairs, normalize=True)
    if not isinstance(scores, list):
        scores = [scores]
    ranked = sorted(zip(hits, scores), key=lambda x: x[1], reverse=True)
    return [h for h, s in ranked[:top_n]]


def fetch_group(client, group_id):
    """按 group_id 拉取同组全部元素（段落+表格+图片），按文档顺序排列"""
    items = client.query(
        COLLECTION, filter=f'group_id == "{group_id}"',
        output_fields=["content", "content_type", "image_path",
                       "element_index", "page"], limit=100)
    return sorted(items, key=lambda x: x["element_index"])


def retrieve(client, query, recall_k=20, rerank_n=5):
    """完整检索链路：混合召回 -> reranker精排 -> 按group补齐关联元素"""
    recalled = hybrid_search(client, query, top_k=recall_k)     # 粗排
    top_hits = rerank(query, recalled, top_n=rerank_n)          # 精排

    seen, context_items, images = set(), [], set()
    for h in top_hits:
        e = h["entity"]
        for item in fetch_group(client, e["group_id"]):        # 关联补齐
            key = (e["group_id"], item["element_index"])
            if key in seen:
                continue
            seen.add(key)
            context_items.append(item)
            if item.get("image_path"):
                images.add(item["image_path"])
        for img in (e.get("related_images") or []):
            images.add(img)

    return {"hits": top_hits, "context_items": context_items,
            "images": list(images)}
