# Biomarker Annotation Pipeline

## 项目说明

`biomarker_annotation_project` 是当前使用的生物标志物抽取流程，统一入口为 `run_pipeline.py`。

主要功能：

- PubMed 摘要抓取/回填
- DeepSeek 抽取 biomarker
- 可选 DeepSeek normalize（标准化 biomarker 名称）
- 统计 biomarker 在文章中的出现频次（按文章去重）
- 所有产物统一输出到 `output/`
- 可进一步导入cytoscape软件生成PPI网络

说明：PPI network 步骤已从主流程移除。

## 流程入口

- 主入口：`run_pipeline.py`
- 主配置：`pipeline_config.json`

执行顺序（`--mode all`）：

1. Fetch：根据 `pipeline.fetch_mode` 抓取或回填 Abstract
2. Annotate：调用 DeepSeek 识别 biomarker
3. Stats：可先 normalize，再输出统计 CSV

## 依赖

建议 Python 3.10+。

```bash
cd biomarker_annotation_project
pip install -r requirement.txt
```

## 配置说明

配置文件：`pipeline_config.json`

主要区块：

- `pipeline`：Abstract 抓取
- `annotation`：标注、normalize、统计

关键参数：

- `pipeline.fetch_mode`: `pmid_csv` 或 `query`
- `pipeline.input_csv`: `pmid_csv` 模式输入文件
- `pipeline.output_csv`: Fetch 输出（默认 `output/abstract_filled.csv`）
- `pipeline.pubmed.request_max_retries`: PubMed 批次请求最大重试次数
- `pipeline.pubmed.retry_backoff_seconds`: PubMed 重试退避基数（秒）
- `annotation.input_file`: 标注输入文件
- `annotation.output_file`: 标注输出（默认 `output/biomarker_data.csv`）
- `annotation.failure_file`: 失败记录输出
- `annotation.processed_file`: 输入级处理状态 checkpoint（默认 `output/biomarker_data.processed.csv`）
- `annotation.run.retry_failed_on_resume`: `resume=true` 时是否重试历史失败记录（默认 `false`）
- `annotation.stats.enabled`: 是否执行统计
- `annotation.stats.skip_annotation_if_output_exists`: 仅当当前输入签名已有历史结果时跳过识别
- `annotation.stats.normalize_with_deepseek`: 统计前是否 normalize
- `annotation.stats.normalized_output_csv`: normalize 后 CSV 路径

API Key 优先级：

1. 环境变量 `DEEPSEEK_API_KEY`
2. `annotation.api.api_key`

## 运行方式

```bash
cd biomarker_annotation_project

# 安装依赖
pip install -r requirement.txt

# 建议设置环境变量
export DEEPSEEK_API_KEY="your_api_key"

# 全流程（fetch + annotate + stats）
python3 run_pipeline.py

# 仅 fetch
python3 run_pipeline.py --mode fetch

# 仅 annotate（包含统计）
python3 run_pipeline.py --mode annotate
```

## 输入输出

输入要求：

- Fetch（`pmid_csv`）输入需包含 `PMID`
- 标注输入需包含 `Abstract`

输出目录：`output/`

默认输出文件：

- `output/abstract_filled.csv`
- `output/biomarker_data.csv`
- `output/biomarker_data.failures.csv`
- `output/biomarker_data.processed.csv`
- `output/biomarker_data.normalized.csv`
- `output/biomarker_data.biomarker_stats.csv`

字段说明：

- `biomarker_data.csv`：
  `source_row_id,text,biomarker,label,original_abstract,api_retry_count,input_signature`
- `biomarker_data.failures.csv`：
  `source_row_id,error_type,error_detail,status_code,retry_count,raw_excerpt,input_signature`
- `biomarker_data.processed.csv`：
  `source_row_id,status,input_signature`
- `biomarker_data.biomarker_stats.csv`：
  `biomarker,article_count`

## 关键行为

- 若 `output/biomarker_data.csv` 已存在且非空，且 `skip_annotation_if_output_exists=true`，仅当当前输入签名已有历史处理记录时会跳过识别并直接统计。
- `resume=true` 时会按 `input_signature` 隔离断点，避免跨输入文件误跳过。
- `resume=true` 且 `retry_failed_on_resume=false` 时，会跳过历史已处理记录（包括失败、空摘要、无实体），避免重复调用 API。
- `resume=true` 且 `retry_failed_on_resume=true` 时，仅重试历史失败记录，其它已处理记录会继续跳过。
- 若 normalize 失败（如网络异常或 JSON 解析失败），会回退原值，仍生成 normalized CSV 并继续统计。
- normalize 过程在 `biomarker_normalizer.py` 模块化实现，支持拆小批次重试。

## 模块职责

- `run_pipeline.py`：统一入口与模式控制
- `pubmed_fetcher.py`：PubMed 抓取/回填
- `valll.py`：标注执行器（内部）
- `annotation_pipeline.py`：逐条处理、过滤、缓存落盘
- `deepseek_annotator.py`：DeepSeek API 调用与重试
- `biomarker_transform.py`：抽取结果 JSON 解析和标准化
- `biomarker_normalizer.py`：normalize 映射与 normalized CSV 生成
- `biomarker_stats.py`：频次统计与统计 CSV 输出
- `checkpoint_store.py`：断点续跑与批量写入
- `config_utils.py`：配置加载、校验、API Key 解析

## 常见问题

- `network_retry_exhausted`：
  运行环境无法访问 `https://api.deepseek.com`（DNS/代理/网络限制）。
- `normalize_parse_failed`：
  normalize 返回内容不可解析，流程会自动拆批重试，失败时回退原值。
