# Qwen3-4B Deep Search Agent

这个实验使用教师轨迹 SFT 和多轮 GRPO，训练能够调用 `search`、`visit` 工具的 Qwen3-4B Agent。原始实验说明见：https://zhuanlan.zhihu.com/p/2034621850806957514

## 1. 安装

从源码安装 ms-swift 4.0 以上版本，并安装工具服务依赖：

```bash
pip install qwen-agent openai flask requests pandas numpy tqdm beautifulsoup4 ddgs
```

复制环境变量模板并填写自己的 API Key 与服务器路径：

```bash
cd experiments/rec1_deepsearch
cp .env.example .env
set -a
source .env
set +a
```

`.env` 已被 Git 忽略，禁止把真实 Key 提交到仓库。中文搜索默认使用阿里 IQS，英文搜索默认使用 SearchCans；网页摘要和 Reward Judge 使用百炼兼容接口。

## 2. 启动工具服务

```bash
python search_server.py
curl http://127.0.0.1:5000/health
curl -X POST http://127.0.0.1:5000/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"Qwen3 model architecture"}'
curl -X POST http://127.0.0.1:5000/visit \
  -H 'Content-Type: application/json' \
  -d '{"url":"https://en.wikipedia.org/wiki/Artificial_intelligence","goal":"Summarize the definition"}'
```

GRPO scheduler 通过 `SEARCH_SERVER` 访问该服务。本机部署使用 `http://127.0.0.1:5000`；跨机器部署应填写工具服务器的实际 IP，不能填写 `0.0.0.0`。

## 3. 数据与教师轨迹

输入数据放在 `eval_data/<dataset>.jsonl`，至少包含：

```json
{"question":"question text","answer":"ground-truth answer"}
```

调用 Qwen3-Max 生成轨迹：

```bash
python main.py \
  --model "${MODEL_NAME:-qwen3-max}" \
  --dataset your_dataset \
  --output /data/agenticrl/teacher \
  --max_workers 2 \
  --roll_out_count 1
```

生成后需要过滤无答案、工具 JSON 错误、工具调用失败和答案错误的轨迹。WebShaper、GAIA 和天池 Deep Search 数据也可用于训练或评测。

## 4. 连接 ms-swift

`script/multi_turn.py` 注册 `deep_search_scheduler`，`script/orm.py` 注册 `deep_search_reward`。这两个文件基于 ms-swift 对应源码修改；使用时需根据已安装的 ms-swift 版本合并到相应模块，避免盲目覆盖版本不同的文件。

关键运行配置全部来自环境变量：

- `SEARCH_SERVER`：工具服务地址。
- `DASHSCOPE_API_KEY`：网页摘要与 Judge Key。
- `JUDGE_MODEL`：Judge 模型，默认 `qwen-plus`。
- `AGENTICRL_LOG_DIR`：rollout 与 Judge 日志目录。

## 5. 8xA100 训练

默认资源布局：

- SFT：GPU 0-7，共 8 个进程。
- rollout：GPU 0-1，vLLM TP=2。
- GRPO：GPU 2-7，共 6 个训练进程。

先在 `.env` 中设置 `MODEL_PATH`、`SFT_DATASET` 和 `SFT_OUTPUT_DIR`，再执行：

```bash
bash script/final_lora.sh
```

设置产生的 `ADAPTER_PATH` 后合并 LoRA：

```bash
bash script/merge_lora.sh
```

设置 `SFT_MODEL`、`GRPO_DATASET` 和 `GRPO_OUTPUT_DIR`。先启动 rollout：

```bash
bash script/rollout.sh
```

确认 `http://127.0.0.1:9122/health` 正常后，在另一个终端启动训练：

```bash
bash script/grpo.sh
```

A100 40GB 建议先设置：

```bash
export ROLLOUT_MAX_MODEL_LEN=16384
export MAX_TURNS=12
export SFT_GRAD_ACCUM=2
```

完成小规模端到端验证后，再逐步恢复 26K-32K 上下文和 28 轮工具调用。

