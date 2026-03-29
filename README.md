# GPT-2 Local Project

This repository is a small local GPT-2 playground built around a custom PyTorch implementation. It supports:

- loading pretrained GPT-2 weights
- plain text generation with `temperature` and `top_k`
- training on any `.txt` file
- instruction fine-tuning on `instruction / input / output` datasets
- a FastAPI backend
- a React chat frontend
- streaming text output
- local model storage inside the project directory

This is not a ChatGPT-class model. Even after instruction fine-tuning, the base `gpt2` model is still small and limited. The goal here is learning and experimentation.

## Quick Start

Install Python dependencies:

```bash
uv sync
```

Install frontend dependencies:

```bash
cd frontend
npm install
```

Start the backend:

```bash
uv run uvicorn api:app --reload
```

Start the frontend in another terminal:

```bash
cd frontend
npm run dev
```

Check backend health and active device:

```bash
curl http://127.0.0.1:8000/health
```

## How the Project Works

There are three main workflows:

1. Pretrained inference
   The project downloads GPT-2 assets, maps Hugging Face weights into the custom `GPTModel`, and generates text.

2. Plain text training
   The project reads any `.txt` file, tokenizes it into sliding windows, trains the model, and saves a checkpoint.

3. Instruction fine-tuning
   The project formats `instruction / input / output` examples into prompt-response training data, masks the prompt portion from the loss, and continues training from pretrained GPT-2 weights.

The backend serves both normal generation and streaming chat. The frontend calls the streaming chat endpoint and displays the current device and loaded model. Model loading is lazy, so the API can start even before a local checkpoint or pretrained cache is ready.

## File Guide

### Core Model Files

- [config.py](/Users/yunxiang/Nexus/buildLLM/gpt2/config.py)
  Defines the base GPT config used by the custom model. The file currently stores the local default `124M`-style config.

- [model.py](/Users/yunxiang/Nexus/buildLLM/gpt2/model.py)
  Implements the transformer model:
  - `FeedForward`
  - `TransformerBlock`
  - `GPTModel`

  The attention block uses `nn.MultiheadAttention` with an explicit causal mask.

- [main.py](/Users/yunxiang/Nexus/buildLLM/gpt2/main.py)
  Main inference entry point. It contains:
  - pretrained model config overrides for `gpt2`, `gpt2-medium`, `gpt2-large`, `gpt2-xl`
  - device selection logic
  - Hugging Face checkpoint download and local caching
  - conversion from Hugging Face state dict names to the custom model state dict
  - `generate`
  - `generate_stream`
  - `generate_text`
  - `stream_text`
  - a CLI entry point for local generation

### Training Files

- [train.py](/Users/yunxiang/Nexus/buildLLM/gpt2/train.py)
  Trains the model on any `.txt` file.
  Supports:
  - training from scratch
  - continuing from pretrained GPT-2
  - configurable context length, stride, batch size, learning rate, and device
  - built-in sliding-window token dataloader for raw text training

- [train_instruct.py](/Users/yunxiang/Nexus/buildLLM/gpt2/train_instruct.py)
  Instruction fine-tuning script.
  It:
  - loads `.json` or `.jsonl` instruction datasets
  - converts each example into an instruction prompt
  - masks prompt tokens with `-100` so only the response contributes to the loss
  - starts from pretrained GPT-2 weights
  - saves a fine-tuned checkpoint

- [generate_instruction_data.py](/Users/yunxiang/Nexus/buildLLM/gpt2/generate_instruction_data.py)
  Generates a synthetic `1000`-example instruction dataset into [data/instruction_data_large.json](/Users/yunxiang/Nexus/buildLLM/gpt2/data/instruction_data_large.json).

### Prompting and Paths

- [prompting.py](/Users/yunxiang/Nexus/buildLLM/gpt2/prompting.py)
  Contains shared prompt formatters:
  - `format_instruction_example`
  - `format_chat_prompt`

- [paths.py](/Users/yunxiang/Nexus/buildLLM/gpt2/paths.py)
  Defines project-local storage paths and creates them on import:
  - `artifacts/`
  - `artifacts/huggingface/`
  - `artifacts/tiktoken/`

### Backend and Frontend

- [api.py](/Users/yunxiang/Nexus/buildLLM/gpt2/api.py)
  FastAPI backend.
  It provides:
  - health endpoint
  - pretrained model loading
  - checkpoint loading
  - plain generation
  - chat generation
  - streaming chat generation

- [frontend/src/App.jsx](/Users/yunxiang/Nexus/buildLLM/gpt2/frontend/src/App.jsx)
  Main React chat app.
  It:
  - stores message history
  - reads backend health status
  - sends requests to `/chat/stream`
  - renders streaming output incrementally

- [frontend/src/styles.css](/Users/yunxiang/Nexus/buildLLM/gpt2/frontend/src/styles.css)
  Frontend styling.

- [frontend/src/main.jsx](/Users/yunxiang/Nexus/buildLLM/gpt2/frontend/src/main.jsx)
  React entry point.

- [frontend/vite.config.js](/Users/yunxiang/Nexus/buildLLM/gpt2/frontend/vite.config.js)
  Vite config for the frontend dev server and build.

- [frontend/package.json](/Users/yunxiang/Nexus/buildLLM/gpt2/frontend/package.json)
  Frontend dependencies and scripts.

### Data, Checkpoints, and Assets

- [data/instruction_data_large.json](/Users/yunxiang/Nexus/buildLLM/gpt2/data/instruction_data_large.json)
  Synthetic `1000`-example instruction dataset generated by the script above.

- [checkpoints](/Users/yunxiang/Nexus/buildLLM/gpt2/checkpoints)
  Saved fine-tuned or trained model checkpoints.

- [artifacts](/Users/yunxiang/Nexus/buildLLM/gpt2/artifacts)
  Local pretrained model and tokenizer cache.

### Miscellaneous Files

- [pyproject.toml](/Users/yunxiang/Nexus/buildLLM/gpt2/pyproject.toml)
  Python project metadata and dependencies.

- [uv.lock](/Users/yunxiang/Nexus/buildLLM/gpt2/uv.lock)
  Locked Python dependency versions.

- [mps.py](/Users/yunxiang/Nexus/buildLLM/gpt2/mps.py)
  A small scratch script that checks MPS availability. It is not part of the main application flow.

- [causal_attention.py](/Users/yunxiang/Nexus/buildLLM/gpt2/causal_attention.py)
- [multiheadwrapper.py](/Users/yunxiang/Nexus/buildLLM/gpt2/multiheadwrapper.py)
- [mulithead_attention.py](/Users/yunxiang/Nexus/buildLLM/gpt2/mulithead_attention.py)

  These appear to be earlier attention experiments and are not used by the current main training and serving pipeline.

## Install and Dependencies

Python dependencies are declared in [pyproject.toml](/Users/yunxiang/Nexus/buildLLM/gpt2/pyproject.toml).

Main Python packages:

- `torch`
- `transformers`
- `tiktoken`
- `fastapi`
- `uvicorn`

Install them with:

```bash
uv sync
```

Frontend dependencies are installed with:

```bash
cd frontend
npm install
```

## Run Pretrained GPT-2 from CLI

Example:

```bash
uv run python main.py \
  --model-name gpt2 \
  --prompt "Every effort moves" \
  --max-new-tokens 80 \
  --temperature 0.8 \
  --top-k 40
```

Supported arguments:

- `--model-name`
- `--prompt`
- `--max-new-tokens`
- `--temperature`
- `--top-k`
- `--device`

Model assets are downloaded into the local [artifacts](/Users/yunxiang/Nexus/buildLLM/gpt2/artifacts) directory.

## Train on Any TXT File

Run:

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

To continue from pretrained GPT-2:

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

Useful notes:

- the input file must be long enough for the selected `context-length`
- the script splits data into train and validation parts
- the checkpoint is saved to the path you provide in `--output`

## Instruction Fine-Tuning

Expected data format:

```json
[
  {
    "instruction": "Translate the sentence to Chinese.",
    "input": "Large language models are useful.",
    "output": "大语言模型很有用。"
  }
]
```

Run with the generated `1000`-example dataset:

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

Recommended training range:

- first try: `10` epochs
- stronger try: `20` epochs
- `100` epochs is possible but likely to overfit this dataset

Fine-tuning here means continuing training from pretrained GPT-2 weights on instruction-style data.

## Start the Backend

Run:

```bash
uv run uvicorn api:app --reload
```

Default address:

```text
http://127.0.0.1:8000
```

Available endpoints:

- `GET /health`
- `POST /load/pretrained`
- `POST /load/checkpoint`
- `POST /generate`
- `POST /chat`
- `POST /chat/stream`

### Health Check

```bash
curl http://127.0.0.1:8000/health
```

### Load a Checkpoint

```bash
curl -X POST http://127.0.0.1:8000/load/checkpoint \
  -H "Content-Type: application/json" \
  -d '{
    "checkpoint_path": "checkpoints/instruct-model-large.pt"
  }'
```

### Non-Streaming Generation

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

### Streaming Chat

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

## Start the Frontend

Run in another terminal:

```bash
cd frontend
npm run dev
```

Default frontend URL:

```text
http://localhost:5173
```

Default backend target:

```text
http://localhost:8000
```

To override the backend URL, create [frontend/.env](/Users/yunxiang/Nexus/buildLLM/gpt2/frontend/.env):

```bash
echo 'VITE_API_BASE_URL=http://127.0.0.1:8000' > frontend/.env
```

## Model Storage

This project stores model files locally:

- [artifacts/huggingface](/Users/yunxiang/Nexus/buildLLM/gpt2/artifacts/huggingface)
- [artifacts/tiktoken](/Users/yunxiang/Nexus/buildLLM/gpt2/artifacts/tiktoken)
- [checkpoints](/Users/yunxiang/Nexus/buildLLM/gpt2/checkpoints)

It does not rely on `~/.cache` for its main project assets.

## Device Selection

The code chooses devices in this order:

1. `mps`
2. `cuda`
3. `cpu`

Check backend device:

```bash
curl http://127.0.0.1:8000/health
```

Check PyTorch MPS directly:

```bash
uv run python -c "import torch; print(torch.backends.mps.is_available())"
```

Important:

- if `torch.backends.mps.is_available()` is `False`, the project cannot force MPS on its own
- that means the limitation is in the local PyTorch environment, not in the app code

## Recommended End-to-End Flow

1. `uv sync`
2. `cd frontend && npm install`
3. `uv run uvicorn api:app --reload`
4. `curl http://127.0.0.1:8000/health`
5. `cd frontend && npm run dev`
6. train a model if needed with `train.py` or `train_instruct.py`
7. load the resulting checkpoint with `/load/checkpoint`
8. chat in the frontend

## Notes and Expectations

- Raw GPT-2 is a continuation model, not a modern chat model.
- The React UI can look like chat, but the actual intelligence still depends on the underlying model.
- Instruction fine-tuning improves behavior, but it will not make base `gpt2` behave like ChatGPT.
- The synthetic `1000`-example instruction dataset is useful for local experimentation, not for production-quality assistant behavior.
