# GPT-2 本地项目说明

这个仓库是一个基于自定义 PyTorch GPT 模型的本地实验项目，当前支持：

- 加载预训练 GPT-2 权重
- 使用 `temperature` 和 `top_k` 采样生成文本
- 用任意 `.txt` 文件训练
- 用 `instruction / input / output` 数据做 instruction finetuning
- 用 FastAPI 提供后端
- 用 React 提供聊天前端
- 支持流式输出
- 把模型文件保存在当前项目目录内

要先说明一点：这个项目的目标是学习和实验，不是直接做出 ChatGPT 级别的聊天模型。即使做了 instruction finetuning，基础模型 `gpt2` 依然很小，能力有限。

## 快速开始

安装 Python 依赖：

```bash
uv sync
```

安装前端依赖：

```bash
cd frontend
npm install
```

启动后端：

```bash
uv run uvicorn api:app --reload
```

在另一个终端启动前端：

```bash
cd frontend
npm run dev
```

检查后端健康状态和当前设备：

```bash
curl http://127.0.0.1:8000/health
```

## 项目整体工作流

当前仓库主要有三条主线：

1. 预训练推理
   下载 GPT-2 资源，把 Hugging Face 权重映射到自定义 `GPTModel` 中，然后做文本生成。

2. 普通文本训练
   读取任意 `.txt` 文件，切成滑动窗口 token 序列，训练模型，并保存 checkpoint。

3. Instruction 微调
   把 `instruction / input / output` 数据格式化成 prompt-response 训练样本，对 response 部分计算 loss，在预训练 GPT-2 权重基础上继续训练。

后端负责提供普通生成、聊天生成和流式聊天接口；前端负责调用流式接口并显示当前设备和当前模型。

## 文件说明

### 核心模型文件

- [config.py](/Users/yunxiang/Nexus/buildLLM/gpt2/config.py)
  定义基础 GPT 配置。当前保存的是本地默认的 `124M` 风格配置。

- [model.py](/Users/yunxiang/Nexus/buildLLM/gpt2/model.py)
  实现 Transformer 模型结构：
  - `FeedForward`
  - `TransformerBlock`
  - `GPTModel`

  当前注意力部分使用 `nn.MultiheadAttention`，并显式传入 causal mask。

- [main.py](/Users/yunxiang/Nexus/buildLLM/gpt2/main.py)
  这是推理入口，里面包含：
  - `gpt2`、`gpt2-medium`、`gpt2-large`、`gpt2-xl` 的预训练配置覆盖
  - 设备选择逻辑
  - Hugging Face 模型下载和本地缓存
  - Hugging Face 权重名到自定义模型权重名的映射
  - `generate`
  - `generate_stream`
  - `generate_text`
  - `stream_text`
  - 命令行生成入口

### 训练文件

- [dataload.py](/Users/yunxiang/Nexus/buildLLM/gpt2/dataload.py)
  把原始文本切成滑动窗口 token 数据集，供 `train.py` 使用。

- [train.py](/Users/yunxiang/Nexus/buildLLM/gpt2/train.py)
  用任意 `.txt` 文件训练模型。
  支持：
  - 从零训练
  - 从预训练 GPT-2 继续训练
  - 自定义上下文长度、步长、batch size、学习率和设备

- [train_instruct.py](/Users/yunxiang/Nexus/buildLLM/gpt2/train_instruct.py)
  instruction finetuning 脚本。
  它会：
  - 读取 `.json` 或 `.jsonl` instruction 数据
  - 把每条数据格式化成 instruction prompt
  - 用 `-100` mask 掉 prompt 部分，只对 response 部分算 loss
  - 从预训练 GPT-2 权重开始继续训练
  - 保存微调后的 checkpoint

- [generate_instruction_data.py](/Users/yunxiang/Nexus/buildLLM/gpt2/generate_instruction_data.py)
  生成一份合成的 `1000` 条 instruction 数据，输出到 [data/instruction_data_large.json](/Users/yunxiang/Nexus/buildLLM/gpt2/data/instruction_data_large.json)。

### Prompt 和路径

- [prompting.py](/Users/yunxiang/Nexus/buildLLM/gpt2/prompting.py)
  放共享的 prompt 模板函数：
  - `format_instruction_example`
  - `format_chat_prompt`

- [paths.py](/Users/yunxiang/Nexus/buildLLM/gpt2/paths.py)
  定义项目本地路径，并在导入时自动创建：
  - `artifacts/`
  - `artifacts/huggingface/`
  - `artifacts/tiktoken/`

### 后端和前端

- [api.py](/Users/yunxiang/Nexus/buildLLM/gpt2/api.py)
  FastAPI 后端。
  负责提供：
  - 健康检查接口
  - 预训练模型加载
  - checkpoint 加载
  - 普通文本生成
  - 聊天生成
  - 流式聊天生成

- [frontend/src/App.jsx](/Users/yunxiang/Nexus/buildLLM/gpt2/frontend/src/App.jsx)
  React 聊天页面主组件。
  它会：
  - 保存消息历史
  - 拉取后端健康状态
  - 请求 `/chat/stream`
  - 边接收边显示输出

- [frontend/src/styles.css](/Users/yunxiang/Nexus/buildLLM/gpt2/frontend/src/styles.css)
  前端样式文件。

- [frontend/src/main.jsx](/Users/yunxiang/Nexus/buildLLM/gpt2/frontend/src/main.jsx)
  React 入口。

- [frontend/vite.config.js](/Users/yunxiang/Nexus/buildLLM/gpt2/frontend/vite.config.js)
  Vite 配置。

- [frontend/package.json](/Users/yunxiang/Nexus/buildLLM/gpt2/frontend/package.json)
  前端依赖和脚本。

### 数据、权重和缓存

- [data/instruction_data_large.json](/Users/yunxiang/Nexus/buildLLM/gpt2/data/instruction_data_large.json)
  用脚本生成的 `1000` 条合成 instruction 数据集。

- [checkpoints](/Users/yunxiang/Nexus/buildLLM/gpt2/checkpoints)
  保存训练或微调后的 checkpoint。

- [artifacts](/Users/yunxiang/Nexus/buildLLM/gpt2/artifacts)
  本地缓存的预训练模型和 tokenizer 文件。

### 其他文件

- [pyproject.toml](/Users/yunxiang/Nexus/buildLLM/gpt2/pyproject.toml)
  Python 项目配置和依赖列表。

- [uv.lock](/Users/yunxiang/Nexus/buildLLM/gpt2/uv.lock)
  Python 依赖锁文件。

- [mps.py](/Users/yunxiang/Nexus/buildLLM/gpt2/mps.py)
  一个很小的实验脚本，用来简单测试 MPS 是否可用。它不是主流程的一部分。

- [causal_attention.py](/Users/yunxiang/Nexus/buildLLM/gpt2/causal_attention.py)
- [multiheadwrapper.py](/Users/yunxiang/Nexus/buildLLM/gpt2/multiheadwrapper.py)
- [mulithead_attention.py](/Users/yunxiang/Nexus/buildLLM/gpt2/mulithead_attention.py)

  这些更像早期注意力实验文件，目前不在主训练和主服务流程中使用。

## 安装与依赖

Python 依赖定义在 [pyproject.toml](/Users/yunxiang/Nexus/buildLLM/gpt2/pyproject.toml) 中。

主要 Python 包有：

- `torch`
- `transformers`
- `tiktoken`
- `fastapi`
- `uvicorn`

安装方式：

```bash
uv sync
```

前端依赖安装方式：

```bash
cd frontend
npm install
```

## 命令行运行预训练 GPT-2

示例：

```bash
uv run python main.py \
  --model-name gpt2 \
  --prompt "Every effort moves" \
  --max-new-tokens 80 \
  --temperature 0.8 \
  --top-k 40
```

支持的参数：

- `--model-name`
- `--prompt`
- `--max-new-tokens`
- `--temperature`
- `--top-k`
- `--device`

模型资源会下载到本地 [artifacts](/Users/yunxiang/Nexus/buildLLM/gpt2/artifacts) 目录。

## 用任意 TXT 文件训练

运行：

```bash
uv run python train.py \
  --text-path data/my_text.txt \
  --output checkpoints/model.pt \
  --model-name gpt2 \
  --init scratch \
  --epochs 1 \
  --batch-size 2 \
  --context-length 256 \
  --stride 256
```

如果要在预训练 GPT-2 基础上继续训练：

```bash
uv run python train.py \
  --text-path data/my_text.txt \
  --output checkpoints/model.pt \
  --model-name gpt2 \
  --init pretrained \
  --epochs 1 \
  --batch-size 2 \
  --context-length 256 \
  --stride 256
```

要点：

- 输入 txt 文件必须足够长，至少能覆盖你设定的 `context-length`
- 脚本会自动划分训练集和验证集
- checkpoint 会保存到你通过 `--output` 指定的路径

## Instruction Finetuning

数据格式如下：

```json
[
  {
    "instruction": "Translate the sentence to Chinese.",
    "input": "Large language models are useful.",
    "output": "大语言模型很有用。"
  }
]
```

使用生成好的 `1000` 条数据训练：

```bash
uv run python train_instruct.py \
  --dataset-path data/instruction_data_large.json \
  --output checkpoints/instruct-model-large.pt \
  --model-name gpt2 \
  --epochs 10 \
  --batch-size 2 \
  --context-length 256 \
  --learning-rate 5e-6
```

推荐训练范围：

- 第一轮尝试：`10` 个 epoch
- 想再加强一点：`20` 个 epoch
- `100` 个 epoch 也能跑，但对这个数据集很容易过拟合

这里的 fine-tuning，本质上就是在预训练 GPT-2 权重基础上继续训练 instruction 数据。

## 启动后端

运行：

```bash
uv run uvicorn api:app --reload
```

默认地址：

```text
http://127.0.0.1:8000
```

可用接口：

- `GET /health`
- `POST /load/pretrained`
- `POST /load/checkpoint`
- `POST /generate`
- `POST /chat`
- `POST /chat/stream`

### 健康检查

```bash
curl http://127.0.0.1:8000/health
```

### 加载训练后的 checkpoint

```bash
curl -X POST http://127.0.0.1:8000/load/checkpoint \
  -H "Content-Type: application/json" \
  -d '{
    "checkpoint_path": "checkpoints/instruct-model-large.pt"
  }'
```

### 非流式生成

```bash
curl -X POST http://127.0.0.1:8000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Every effort moves",
    "max_new_tokens": 80,
    "temperature": 0.8,
    "top_k": 40
  }'
```

### 流式聊天

```bash
curl -N -X POST http://127.0.0.1:8000/chat/stream \
  -H "Content-Type: application/json" \
  -d '{
    "system_prompt": "You are a helpful assistant.",
    "messages": [
      {"role": "user", "content": "Explain what a transformer is."}
    ],
    "max_new_tokens": 120,
    "temperature": 0.4,
    "top_k": 20
  }'
```

## 启动前端

在另一个终端运行：

```bash
cd frontend
npm run dev
```

默认前端地址：

```text
http://localhost:5173
```

默认后端地址：

```text
http://localhost:8000
```

如果要修改前端请求的后端地址，可以创建 [frontend/.env](/Users/yunxiang/Nexus/buildLLM/gpt2/frontend/.env)：

```bash
echo 'VITE_API_BASE_URL=http://127.0.0.1:8000' > frontend/.env
```

## 模型文件保存位置

当前项目会把模型相关文件保存在本地：

- [artifacts/huggingface](/Users/yunxiang/Nexus/buildLLM/gpt2/artifacts/huggingface)
- [artifacts/tiktoken](/Users/yunxiang/Nexus/buildLLM/gpt2/artifacts/tiktoken)
- [checkpoints](/Users/yunxiang/Nexus/buildLLM/gpt2/checkpoints)

也就是说，这个项目不依赖 `~/.cache` 来保存主要模型资源。

## 设备选择

代码里的设备选择顺序是：

1. `mps`
2. `cuda`
3. `cpu`

查看后端当前用的是什么设备：

```bash
curl http://127.0.0.1:8000/health
```

直接用 PyTorch 检查 MPS：

```bash
uv run python -c "import torch; print(torch.backends.mps.is_available())"
```

需要注意：

- 如果 `torch.backends.mps.is_available()` 返回 `False`
- 那么项目本身不能强行把设备切到 `mps`
- 这说明问题出在本地 PyTorch 环境，而不是这个仓库的模型代码

## 推荐完整使用流程

1. `uv sync`
2. `cd frontend && npm install`
3. `uv run uvicorn api:app --reload`
4. `curl http://127.0.0.1:8000/health`
5. `cd frontend && npm run dev`
6. 按需运行 `train.py` 或 `train_instruct.py`
7. 用 `/load/checkpoint` 加载训练好的权重
8. 在前端聊天测试

## 预期说明

- 原始 GPT-2 是续写模型，不是现代聊天模型
- 前端看起来像聊天界面，但真实能力仍然取决于底层模型
- instruction finetuning 可以改善行为，但不会把基础 `gpt2` 变成 ChatGPT
- 那份 `1000` 条合成 instruction 数据更适合做本地实验，不适合当成生产级助手数据
