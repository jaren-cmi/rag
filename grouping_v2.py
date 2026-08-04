"""
无标题文档的自动分组策略
多信号融合：版面间距 + 隐式标题 + 图表就近归属 + (可选)语义突变
"""
import os


# ---------- 工具：从 bbox 取几何信息 ----------
def _bbox(elem):
    """MinerU 元素坐标 [x0, y0, x1, y1]，可能缺失"""
    b = elem.get("bbox")
    if b and len(b) == 4:
        return b
    return None


def _text_height(elem):
    b = _bbox(elem)
    return (b[3] - b[1]) if b else 0


def _looks_like_heading(elem, median_height, median_len):
    """隐式标题启发式：字号偏大 + 文本偏短 + 无句末标点"""
    if elem.get("type") != "text":
        return False
    text = (elem.get("text") or "").strip()
    if not text or len(text) > 60:
        return False
    h = _text_height(elem)
    is_big = h > median_height * 1.15 if median_height else False
    is_short = len(text) <= max(30, median_len * 0.4)
    ends_clean = not text.endswith(("，", "。", ",", "."))
    return is_big or (is_short and ends_clean)


def _mk(content, ctype, gid, pid, idx, page, pdf_name,
        image_path="", related_images=None):
    return {"content": content, "content_type": ctype,
            "group_id": gid, "parent_id": pid, "element_index": idx,
            "page": page, "source_file": pdf_name,
            "image_path": image_path, "related_images": related_images or []}


def build_grouped_chunks_v2(
    parse_result, describe_image, html_table_to_text,
    img_cache=None,
    vertical_gap_ratio=1.8,      # 垂直间距 > 1.8×行高 视为区块边界
    use_semantic=False,          # 是否启用语义突变检测（需传入 embed_fn）
    embed_fn=None,
    semantic_threshold=0.55,     # 相邻段落相似度低于此值视为话题切换
    max_group_elems=12,          # 单个 group 元素上限，防止过大
):
    content_list = parse_result["content_list"]
    pdf_name = parse_result["pdf_name"]
    md_dir = parse_result["md_dir"]
    img_cache = img_cache if img_cache is not None else {}

    # 预统计：中位行高 / 中位文本长度
    heights = [_text_height(e) for e in content_list
               if e.get("type") == "text" and _text_height(e) > 0]
    lens = [len((e.get("text") or "")) for e in content_list
            if e.get("type") == "text"]
    median_h = sorted(heights)[len(heights)//2] if heights else 0
    median_len = sorted(lens)[len(lens)//2] if lens else 0

    # 预计算段落 embedding（仅当启用语义突变检测）
    para_emb = {}
    if use_semantic and embed_fn:
        para_texts, para_idx = [], []
        for i, e in enumerate(content_list):
            if e.get("type") == "text" and len((e.get("text") or "").strip()) >= 10:
                para_texts.append(e["text"][:512]); para_idx.append(i)
        if para_texts:
            dvecs, _ = embed_fn(para_texts)
            para_emb = {idx: v for idx, v in zip(para_idx, dvecs)}

    def _cos(a, b):
        import math
        dot = sum(x*y for x, y in zip(a, b))
        na = math.sqrt(sum(x*x for x in a)); nb = math.sqrt(sum(y*y for y in b))
        return dot/(na*nb) if na and nb else 0.0

    chunks = []
    current_group = 0
    last_paragraph = ""
    prev_elem = None
    prev_para_idx = None
    group_elem_count = 0

    def _new_group():
        nonlocal current_group, group_elem_count, last_paragraph
        current_group += 1
        group_elem_count = 0
        last_paragraph = ""

    for idx, elem in enumerate(content_list):
        etype = elem.get("type")
        page = elem.get("page_idx", 0)

        # ---------- 判断是否开启新 group（仅对文本触发边界）----------
        start_new = False
        if idx == 0:
            start_new = True
        elif etype == "text":
            if _looks_like_heading(elem, median_h, median_len):
                start_new = True
            elif prev_elem is not None:
                pb, cb = _bbox(prev_elem), _bbox(elem)
                same_page = prev_elem.get("page_idx") == page
                if same_page and pb and cb and median_h:
                    gap = cb[1] - pb[3]
                    if gap > median_h * vertical_gap_ratio:
                        start_new = True
            if (not start_new and use_semantic
                    and idx in para_emb and prev_para_idx in (para_emb or {})):
                if _cos(para_emb[idx], para_emb[prev_para_idx]) < semantic_threshold:
                    start_new = True
            if group_elem_count >= max_group_elems:
                start_new = True

        if idx == 0:
            _new_group()
        elif start_new:
            _new_group()

        gid = f"{pdf_name}_g{current_group}"
        pid = f"{pdf_name}_s{current_group}"

        # ---------- 生成 chunk（图表就近归属 last_paragraph）----------
        if etype == "text":
            text = (elem.get("text") or "").strip()
            if len(text) >= 3:
                last_paragraph = text[:300]
                chunks.append(_mk(text, "paragraph", gid, pid, idx, page, pdf_name))
                prev_para_idx = idx
                group_elem_count += 1

        elif etype == "table":
            caption = " ".join(elem.get("table_caption", []) or [])
            table_text = html_table_to_text(elem.get("table_body", ""))
            content = (f"【上下文】{last_paragraph}\n"
                       f"【表格说明】{caption}\n【表格内容】\n{table_text}")
            chunks.append(_mk(content, "table", gid, pid, idx, page, pdf_name,
                              image_path=elem.get("img_path", "")))
            group_elem_count += 1

        elif etype == "image":
            img_rel = elem.get("img_path", "")
            img_abs = os.path.join(md_dir, img_rel)
            caption = " ".join(elem.get("img_caption", []) or [])
            if not os.path.exists(img_abs):
                prev_elem = elem; continue
            if img_rel in img_cache:
                desc = img_cache[img_rel]
            else:
                try:
                    desc = describe_image(img_abs)
                except Exception as e:
                    desc = f"[图像描述失败: {e}]"
                img_cache[img_rel] = desc
            content = (f"【上下文】{last_paragraph}\n"
                       f"【图片标题】{caption}\n【图片描述】{desc}")
            chunks.append(_mk(content, "image_caption", gid, pid, idx, page,
                              pdf_name, image_path=img_rel))
            group_elem_count += 1

        prev_elem = elem

    # 回填 related_images
    group_imgs = {}
    for c in chunks:
        if c["image_path"]:
            group_imgs.setdefault(c["group_id"], []).append(c["image_path"])
    for c in chunks:
        c["related_images"] = group_imgs.get(c["group_id"], [])

    return chunks
