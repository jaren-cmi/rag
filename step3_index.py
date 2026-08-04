"""Step 3: 建集合（多向量 + 关联字段）并写入 Milvus"""
from pymilvus import MilvusClient, DataType
from config import COLLECTION, DENSE_DIM, embed_texts


def create_collection(client: MilvusClient):
    if client.has_collection(COLLECTION):
        client.drop_collection(COLLECTION)

    schema = client.create_schema(auto_id=True, enable_dynamic_field=True)
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("dense", DataType.FLOAT_VECTOR, dim=DENSE_DIM)
    schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
    schema.add_field("content", DataType.VARCHAR, max_length=8192)
    schema.add_field("content_type", DataType.VARCHAR, max_length=32)
    # ---- 关联关系字段 ----
    schema.add_field("group_id", DataType.VARCHAR, max_length=64)
    schema.add_field("parent_id", DataType.VARCHAR, max_length=64)
    schema.add_field("element_index", DataType.INT64)
    schema.add_field("page", DataType.INT64)
    schema.add_field("source_file", DataType.VARCHAR, max_length=256)
    schema.add_field("image_path", DataType.VARCHAR, max_length=512)
    schema.add_field("related_images", DataType.JSON)

    ip = client.prepare_index_params()
    ip.add_index(field_name="dense", index_type="HNSW", metric_type="COSINE",
                 params={"M": 16, "efConstruction": 200})
    ip.add_index(field_name="sparse", index_type="SPARSE_INVERTED_INDEX",
                 metric_type="IP")
    client.create_collection(COLLECTION, schema=schema, index_params=ip)


def index_chunks(client: MilvusClient, chunks: list):
    texts = [c["content"][:8000] for c in chunks]
    dense, sparse = embed_texts(texts)
    rows = []
    for i, c in enumerate(chunks):
        rows.append({
            "dense": dense[i], "sparse": sparse[i],
            "content": c["content"][:8000], "content_type": c["content_type"],
            "group_id": c["group_id"], "parent_id": c["parent_id"],
            "element_index": c["element_index"], "page": c["page"],
            "source_file": c["source_file"], "image_path": c["image_path"],
            "related_images": c["related_images"],
        })
    client.insert(COLLECTION, rows)
    client.flush(COLLECTION)
    print(f"已写入 {len(rows)} 条记录")
