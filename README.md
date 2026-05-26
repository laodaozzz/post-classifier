# post-classifier

[English](#english) | [中文](#中文)

---

## English

A Python script that classifies Chinese social media posts into 100 predefined categories using an LLM API. It reads CSV files, sends each post to the model, and outputs results with category ID, name, and classification reason. Supports checkpoint-based resume for large datasets.

### Features

- 100 categories across 6 domains (AI, engineering, content ops, etc.)
- Concurrent processing with configurable thread count
- Rate limiting and exponential backoff for API reliability
- Checkpoint-based resume — pick up where you left off after interruption
- GBK-encoded CSV support for Chinese datasets

### Installation

```bash
pip install -r requirements.txt
```

### Usage

```bash
export OPENAI_API_KEY="sk-xxxxxx"
python classify_posts.py
```

Configuration is at the top of `classify_posts.py`: input/output paths, API endpoint, concurrency, etc.

### Data Files

- `cat.json` — category taxonomy (6 domains, 100 categories)
- `ceshi.csv` — test dataset (small, GBK-encoded)

Output columns appended to CSV: `AI_分类ID`, `AI_分类名称`, `AI_分类理由`.

---

## 中文

一个 Python 脚本，使用大模型 API 将中文社交媒体帖子自动归类到 100 个预定义类别。读取 CSV 文件，逐条发送给模型，输出分类 ID、类别名称和分类理由。支持断点续传，适合大批量数据处理。

### 功能特点

- 6 大领域、100 个细分类别（AI 技术、软件工程、自媒体运营等）
- 多线程并发处理，线程数可配置
- 全局速率限制 + 指数退避，避免触发 API 限流
- 断点续传：中断后可从上次位置继续
- 支持 GBK 编码的中文 CSV 文件

### 安装

```bash
pip install -r requirements.txt
```

### 使用

```bash
export OPENAI_API_KEY="sk-xxxxxx"
python classify_posts.py
```

脚本顶部配置区可修改输入/输出路径、API 地址、并发数等参数。

### 数据文件

- `cat.json` — 分类体系（6 大领域，100 个类别）
- `ceshi.csv` — 测试数据集（小规模，GBK 编码）

输出 CSV 新增列：`AI_分类ID`、`AI_分类名称`、`AI_分类理由`。

---

## License

MIT
