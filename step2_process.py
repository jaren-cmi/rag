"""Step 2: VLM 生成图像描述 + 表格处理工具函数"""
import os
import base64
from io import StringIO
from config import vlm_client, VLM_MODEL


def encode_image(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def describe_image(image_path: str) -> str:
    """VLM 生成图像描述（逐字读出图中文字/数值），供检索用"""
    b64 = encode_image(image_path)
    prompt = ("这是工艺/设备文档中的图片（软件界面截图、设备示意图或图表）。"
              "请详细描述内容，尤其逐字读出所有可见文字、标签、数值、读数、"
              "状态和参数（温度、压力、流量、按钮名等），用于检索。")
    resp = vlm_client.chat.completions.create(
        model=VLM_MODEL, max_tokens=800,
        messages=[{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url",
             "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}]}])
    return resp.choices[0].message.content.strip()


def html_table_to_text(table_html: str) -> str:
    """表格 HTML -> 行序列化文本，保留字段对应关系"""
    try:
        import pandas as pd
        dfs = pd.read_html(StringIO(table_html))
        if not dfs:
            return table_html
        rows = []
        for _, row in dfs[0].iterrows():
            rows.append(", ".join(f"{c}: {v}" for c, v in row.items()))
        return "\n".join(rows)
    except Exception:
        return table_html  # 兜底：保留原始 HTML
