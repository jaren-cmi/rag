"""灌库前检查分组质量：查看每个 group 的元素构成"""
from collections import defaultdict


def inspect(chunks):
    g = defaultdict(list)
    for c in chunks:
        g[c["group_id"]].append(c)
    for gid, items in g.items():
        print(f"\n=== {gid} ({len(items)} 个元素) ===")
        for it in items:
            preview = it["content"][:60].replace("\n", " ")
            print(f"  [{it['content_type']:13}] p{it['page']} | {preview}")

    # 统计
    sizes = [len(v) for v in g.values()]
    if sizes:
        print(f"\n--- 统计 ---")
        print(f"group 总数: {len(sizes)}")
        print(f"平均大小: {sum(sizes)/len(sizes):.1f}")
        print(f"最大/最小: {max(sizes)}/{min(sizes)}")
        isolated = sum(1 for v in g.values()
                       if any(c['content_type'] in ('table', 'image_caption') for c in v)
                       and not any(c['content_type'] == 'paragraph' for c in v))
        print(f"孤立图表 group（无解释段落）: {isolated}")
