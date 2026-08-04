"""Step 1: MinerU 解析 PDF，输出 markdown、content_list.json 和图片"""
import os
import json
from magic_pdf.data.data_reader_writer import FileBasedDataWriter, FileBasedDataReader
from magic_pdf.data.dataset import PymuDocDataset
from magic_pdf.model.doc_analyze_by_custom_model import doc_analyze


def parse_pdf(pdf_path: str, out_dir: str) -> dict:
    """解析 PDF，返回结构化的 content_list 和图片目录"""
    pdf_name = os.path.splitext(os.path.basename(pdf_path))[0]
    image_dir = os.path.join(out_dir, pdf_name, "images")
    md_dir = os.path.join(out_dir, pdf_name)
    os.makedirs(image_dir, exist_ok=True)

    image_writer = FileBasedDataWriter(image_dir)
    md_writer = FileBasedDataWriter(md_dir)

    reader = FileBasedDataReader("")
    ds = PymuDocDataset(reader.read(pdf_path))
    # OCR 模式对含截图/扫描件更稳；也可用 ds.apply(doc_analyze, ocr=False)
    infer_result = ds.apply(doc_analyze, ocr=True)
    pipe_result = infer_result.pipe_ocr_mode(image_writer)

    image_rel_dir = os.path.basename(image_dir)
    content_list = pipe_result.get_content_list(image_rel_dir)

    pipe_result.dump_md(md_writer, f"{pdf_name}.md", image_rel_dir)
    with open(os.path.join(md_dir, f"{pdf_name}_content_list.json"),
              "w", encoding="utf-8") as f:
        json.dump(content_list, f, ensure_ascii=False, indent=2)

    return {"pdf_name": pdf_name, "content_list": content_list,
            "image_dir": image_dir, "md_dir": md_dir}


if __name__ == "__main__":
    result = parse_pdf("ald_manual.pdf", "./output")
    print(f"解析完成，共 {len(result['content_list'])} 个元素")
