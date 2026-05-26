import os
import json
import time
import threading
import pandas as pd
from openai import OpenAI, RateLimitError
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

# ================= 配置区 =================

# 【安全】从环境变量读取 API Key，不要把 Key 写死在代码里
# 运行前在终端执行: export OPENAI_API_KEY="sk-xxxxxx"
API_KEY    = os.environ.get("OPENAI_API_KEY", "")
BASE_URL   = "https://token-plan-cn.xiaomimimo.com/v1"
MODEL_NAME = "mimo-v2.5-pro"

# 文件配置
INPUT_CSV    = "ceshi.csv"
OUTPUT_CSV   = "posts_classified.csv"
CHECKPOINT   = "checkpoint.json"       # 断点续传文件
CATEGORIES_JSON_PATH = "cat.json"      # 【改进】直接读取已有的 JSON 文件
TEXT_COLUMN  = "Full Text"             # 根据 ceshi.csv 的实际列名填写
CSV_ENCODING = "gbk"                   # 【重要】ceshi.csv 是 GBK 编码，必须指定

# 运行配置
MAX_RETRIES    = 3
MAX_TEXT_LENGTH = 1500
MAX_WORKERS    = 2     # 并发线程数，API 速率限制较严，建议 1~3
RATE_LIMIT_SLEEP = 1.5 # 每次请求后的基础间隔（秒），防触发速率限制

# ================= 加载类别数据 =================

# 【改进】直接从 cat.json 读取，不需要在代码里粘贴 JSON 字符串
def load_categories(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    # 将类别整理成扁平列表，便于 prompt 引用
    flat = []
    for domain_block in data.get("categories", []):
        domain = domain_block["domain"]
        for item in domain_block["items"]:
            flat.append({
                "id":       item["id"],
                "domain":   domain,
                "name":     item["name"],
                "keywords": item["keywords"],
            })
    return json.dumps(flat, ensure_ascii=False, indent=2)

CATEGORIES_STR = load_categories(CATEGORIES_JSON_PATH)

# ================= 初始化客户端与 Prompt =================

if not API_KEY:
    raise SystemExit("错误: 未设置 OPENAI_API_KEY 环境变量。请执行: export OPENAI_API_KEY=\"sk-xxxxxx\"")

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

SYSTEM_PROMPT = f"""
你是一个专业的内容分类专家。请仔细阅读用户提供的帖子内容，并将其归类到最合适的 1 个类别中。
以下是所有可选的类别（包含领域、ID、类别名称和关键词）：
{CATEGORIES_STR}

【输出要求】
1. 只输出 JSON，不要包含任何其他文字或 Markdown 标记（不要 ```json）。
2. 必须包含三个字段：
   - "category_id": 匹配到的类别 ID（数字）
   - "category_name": 匹配到的类别名称（字符串）
   - "reason": 简短的分类理由（10-20 个字）

【输出示例】
{{"category_id": 12, "category_name": "Claude Code基础与环境配置", "reason": "帖子提到了Claude Code的安装教程"}}
"""

# ================= 断点续传 =================

def load_checkpoint(path: str) -> dict:
    """加载已处理结果，key 为行索引字符串"""
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

# 线程安全的 checkpoint 写入锁
_ckpt_lock = threading.Lock()

# 全局速率限制：确保任意两次 API 请求之间至少间隔 RATE_LIMIT_SLEEP 秒
_rate_lock = threading.Lock()
_last_request_time = 0.0

def rate_limit():
    """全局速率限制器，跨线程强制间隔"""
    global _last_request_time
    with _rate_lock:
        now = time.time()
        elapsed = now - _last_request_time
        if elapsed < RATE_LIMIT_SLEEP:
            time.sleep(RATE_LIMIT_SLEEP - elapsed)
        _last_request_time = time.time()

def save_checkpoint(path: str, results: dict):
    with _ckpt_lock:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

# ================= 核心处理函数 =================

def classify_post(text: str) -> dict:
    """调用大模型对单条文本进行分类，失败自动重试"""
    if pd.isna(text) or str(text).strip() == "":
        return {"category_id": None, "category_name": "内容为空", "reason": "空文本"}

    truncated_text = str(text)[:MAX_TEXT_LENGTH]

    for attempt in range(MAX_RETRIES):
        try:
            rate_limit()  # 全局限流，跨线程生效
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"请对以下帖子进行分类：\n\n{truncated_text}"}
                ],
                response_format={"type": "json_object"},  # 【改进】启用 JSON 模式，更稳定
                temperature=0.1,
                max_tokens=150,
            )

            result_text = response.choices[0].message.content.strip()

            # 兜底清理（部分模型忽略 json_object 设置时的保险）
            result_text = result_text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()

            return json.loads(result_text)

        except json.JSONDecodeError:
            print(f"\n[警告] 第 {attempt+1} 次 JSON 解析失败，原始返回: {result_text!r}")
        except RateLimitError:
            wait = 10 * (2 ** attempt)  # 429 专用退避：10s, 20s, 40s
            print(f"\n[限流] 第 {attempt+1} 次触发速率限制，等待 {wait}s 后重试...")
            time.sleep(wait)
            continue
        except Exception as e:
            print(f"\n[错误] 第 {attempt+1} 次请求出错: {e}")

        time.sleep(2 ** attempt)  # 指数退避：2s, 4s, 8s

    return {"category_id": -1, "category_name": "分类失败", "reason": "API 连续报错或返回格式异常"}


def classify_row(args: tuple) -> tuple:
    """供线程池调用的包装函数，返回 (index, result)"""
    index, text = args
    result = classify_post(text)
    return index, result

# ================= 主程序 =================

def main():
    print(f"正在加载数据集: {INPUT_CSV} (编码: {CSV_ENCODING}) ...")
    try:
        df = pd.read_csv(INPUT_CSV, encoding=CSV_ENCODING)
    except FileNotFoundError:
        print(f"[错误] 找不到文件 {INPUT_CSV}，请检查路径。")
        return
    except UnicodeDecodeError:
        print(f"[错误] 编码不匹配，请尝试修改 CSV_ENCODING 为 'utf-8' 或 'gbk'。")
        return

    if TEXT_COLUMN not in df.columns:
        print(f"[错误] 未找到列 '{TEXT_COLUMN}'，现有列：{list(df.columns)}")
        return

    # 【改进】加载断点，跳过已处理的行
    checkpoint = load_checkpoint(CHECKPOINT)
    pending = [(i, row[TEXT_COLUMN]) for i, row in df.iterrows()
               if str(i) not in checkpoint]

    print(f"共 {len(df)} 条，已完成 {len(checkpoint)} 条，待处理 {len(pending)} 条。")
    print(f"使用 {MAX_WORKERS} 个并发线程开始处理...\n")

    # 【改进】并发处理
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(classify_row, item): item[0] for item in pending}

        with tqdm(total=len(pending), desc="分类进度") as pbar:
            for future in as_completed(futures):
                index, result = future.result()
                checkpoint[str(index)] = result
                pbar.update(1)

                # 每处理 20 条自动保存断点
                if len(checkpoint) % 20 == 0:
                    save_checkpoint(CHECKPOINT, checkpoint)

    # 最终保存断点
    save_checkpoint(CHECKPOINT, checkpoint)

    # 将结果写回 DataFrame
    df["AI_分类ID"]   = df.index.map(lambda i: checkpoint.get(str(i), {}).get("category_id"))
    df["AI_分类名称"] = df.index.map(lambda i: checkpoint.get(str(i), {}).get("category_name"))
    df["AI_分类理由"] = df.index.map(lambda i: checkpoint.get(str(i), {}).get("reason"))

    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\n✅ 处理完成！结果已保存至: {OUTPUT_CSV}")
    print(f"   断点文件保留在: {CHECKPOINT}（下次可续跑；确认无误后可删除）")


if __name__ == "__main__":
    # 建议先用前几行测试：
    # df_test = pd.read_csv(INPUT_CSV, encoding=CSV_ENCODING, nrows=5)
    # df_test.to_csv("test_5rows.csv", index=False, encoding="utf-8-sig")
    # 把 INPUT_CSV 临时改为 "test_5rows.csv" 跑一遍确认无误后，再对全量数据运行
    main()
