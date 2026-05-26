# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Single-file Python script (`classify_posts.py`) that classifies Chinese social media posts into 100 categories using an OpenAI-compatible chat API. Reads a CSV, sends each post to the LLM, and outputs results with category ID, name, and reason. Supports checkpoint-based resume for interrupted runs.

## Setup & Running

```bash
pip install -r requirements.txt
export OPENAI_API_KEY="sk-xxxxxx"   # 必须设置
python classify_posts.py
```

## Key Configuration (top of classify_posts.py)

- `OPENAI_API_KEY` — env var, required (script exits early if unset)
- `BASE_URL` / `MODEL_NAME` — API endpoint (currently mimo-v2.5-pro via xiaomimimo.com)
- `INPUT_CSV` / `OUTPUT_CSV` — input/output file paths
- `CSV_ENCODING` — must be `gbk` for the bundled CSVs
- `TEXT_COLUMN` — column containing post text (currently `"Full Text"`)
- `MAX_WORKERS` — concurrent threads (default 2, keep low to avoid rate limits)
- `RATE_LIMIT_SLEEP` — minimum seconds between API calls (default 1.5)

## Data Files (in parent `D:\cat\`)

- `cat.json` — category taxonomy: 6 domains, 100 categories, each with id/name/keywords
- `ceshi.csv` — small test dataset (GBK-encoded)
- `checkpoint.json` — auto-generated resume state (safe to delete after completion)

## Architecture

1. `load_categories()` — flattens `cat.json` into a prompt-ready JSON list
2. `classify_post()` — calls API with retry + exponential backoff (max 3 attempts); handles RateLimitError with longer backoff (10s/20s/40s)
3. `rate_limit()` — global cross-thread rate limiter enforcing minimum interval between requests
4. `classify_row()` — thread pool wrapper returning `(index, result)`
5. `main()` — loads CSV, skips checkpointed rows, processes via `ThreadPoolExecutor`, saves checkpoint every 20 rows, writes output CSV with columns: `AI_分类ID`, `AI_分类名称`, `AI_分类理由`
