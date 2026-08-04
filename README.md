# MinerU + VLM + Milvus 多模态 RAG

针对**包含正文、表格、图片（含软件界面截图/设备示意图）的复杂 PDF 文档**的端到端多模态检索增强生成（RAG）方案。

## 核心特性

- **MinerU 文档解析**：提取正文、表格、图片，输出结构化 `content_list.json`
- **表格处理**：HTML 表格行序列化，保留字段对应关系
- **图片处理**：VLM 生成含图中文字/数值的详细描述（带缓存）
- **无标题文档自动分组**：多信号融合（版面间距 + 隐式标题 + 图表就近归属 + 语义突变）
- **上下文增强**：表格/图片 chunk 自带上文段落，提升召回准确度
- **关联增强**：`group_id / parent_id / element_index` 让相关的段落、表格、图片成组召回
- **混合检索**：BGE-M3 dense + sparse 双路召回 + RRF 融合
- **Reranker 重排序**：bge-reranker-v2-m3 精排
- **关联补齐**：命中后按 `group_id` 把段落、表格、图片一并返回给 LLM

## 处理流程

```
PDF ─MinerU─▶ content_list.json + 图片
                    │
         无标题文档自动分组 (group_id / parent_id / element_index)
                    │
    ┌───────────────┼────────────────┐
  段落            表格               图片
    │          上下文增强          上下文增强+VLM描述
    └──────── BGE-M3 (dense+sparse) ─────────┘
                    │
              写入 Milvus (多向量 + 关联元数据)
                    │
   混合检索(dense+sparse+RRF) → Reranker重排 → 按group_id补齐关联元素
                    │
              多模态 LLM 生成答案 (RAG)
```

## 文件说明

| 文件 | 作用 |
|---|---|
| `config.py` | 全局配置与模型初始化（Milvus / BGE-M3 / reranker / VLM / LLM）|
| `step1_parse.py` | MinerU 解析 PDF |
| `step2_process.py` | VLM 图像描述 + 表格处理工具 |
| `grouping_v2.py` | 无标题文档自动分组（多信号融合）|
| `step3_index.py` | 建 Milvus 集合 + 写入 |
| `step4_search.py` | 混合检索 + Reranker + 关联补齐 |
| `inspect_groups.py` | 灌库前检查分组质量 |
| `main.py` | 端到端主流程入口 |

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 准备 Milvus

- 服务端：参考 [Milvus 官方文档](https://milvus.io/docs) 用 Docker 部署，`MILVUS_URI=http://localhost:19530`
- 或本地轻量版：在 `config.py` 中把 `MILVUS_URI` 改为 `"milvus.db"`

### 3. 配置 API Key

```bash
export OPENAI_API_KEY="your-key"
# 可选：export MILVUS_URI="http://localhost:19530"
```

> 可将 `config.py` 中的 VLM/LLM 替换为本地部署的 Qwen-VL 等模型。

### 4. 运行

```bash
python main.py
```

首次运行会：建集合 → 解析并灌库（打印分组情况）→ 执行示例问答。

## 调参建议

| 参数 | 位置 | 说明 |
|---|---|---|
| `vertical_gap_ratio` | `main.py` ingest | 版面间距边界阈值，1.5~2.5 |
| `semantic_threshold` | `main.py` ingest | 语义突变阈值，0.5~0.65 |
| `max_group_elems` | `main.py` ingest | 单 group 元素上限，防膨胀 |
| `recall_k` | `main.py` ask | 粗排召回数，20~50 |
| `rerank_n` | `main.py` ask | 精排保留数，3~8 |

## 进阶方向

- **原图直接喂多模态 LLM**：把 `retrieve` 返回的 `images` 原图作为图像输入传给 GPT-4o，答案更准
- **图像多模态向量**：新增 CLIP/BGE-VL 向量字段，支持以图搜图
- **VLM 描述缓存持久化**：按文件 hash 缓存到磁盘，避免重复调用
