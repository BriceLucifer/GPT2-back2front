from contextlib import asynccontextmanager
from pathlib import Path

import tiktoken
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from config import GPT_CONFIG_124M
from main import build_pretrained_config, generate_text, get_best_device, load_pretrained_gpt2, stream_text
from model import GPTModel
from paths import ARTIFACTS_DIR
from prompting import format_chat_prompt

CHECKPOINTS_DIR = Path("checkpoints")


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = Field(default=80, ge=1, le=512)
    temperature: float = Field(default=1.0, ge=0.0, le=5.0)
    top_k: int | None = Field(default=50, ge=1, le=50257)


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage]
    system_prompt: str | None = "You are a helpful assistant."
    max_new_tokens: int = Field(default=120, ge=1, le=512)
    temperature: float = Field(default=0.4, ge=0.0, le=5.0)
    top_k: int | None = Field(default=20, ge=1, le=50257)


class LoadPretrainedRequest(BaseModel):
    model_name: str = "gpt2"
    device: str | None = None


class LoadCheckpointRequest(BaseModel):
    checkpoint_path: str
    device: str | None = None


class ModelRuntime:
    def __init__(self):
        self.model: GPTModel | None = None
        self.cfg: dict | None = None
        self.device = get_best_device()
        self.tokenizer: tiktoken.Encoding | None = None
        self.source = "unloaded"
        self.last_error: str | None = None

    def get_tokenizer(self) -> tiktoken.Encoding:
        if self.tokenizer is None:
            self.tokenizer = tiktoken.get_encoding("gpt2")
        return self.tokenizer

    def load_pretrained(self, model_name: str, device: str | None = None):
        self.device = get_best_device(device)
        self.model, self.cfg = load_pretrained_gpt2(model_name=model_name, device=self.device)
        self.source = f"pretrained:{model_name}"
        self.last_error = None

    def load_checkpoint(self, checkpoint_path: str, device: str | None = None):
        self.device = get_best_device(device)
        checkpoint_file = Path(checkpoint_path)
        if not checkpoint_file.exists():
            raise FileNotFoundError(checkpoint_path)

        checkpoint = torch.load(checkpoint_file, map_location=self.device)
        cfg = checkpoint.get("config") or build_pretrained_config("gpt2", GPT_CONFIG_124M)
        model = GPTModel(cfg)
        state_dict = checkpoint["model_state_dict"]
        if (
            "pos_emb.weight" in state_dict
            and state_dict["pos_emb.weight"].size(0) != cfg["context_length"]
        ):
            state_dict["pos_emb.weight"] = state_dict["pos_emb.weight"][: cfg["context_length"]]
        model.load_state_dict(state_dict)
        model.to(self.device)
        model.eval()

        self.model = model
        self.cfg = cfg
        self.source = f"checkpoint:{checkpoint_file}"
        self.last_error = None

    def ensure_model_loaded(self):
        if self.model is not None and self.cfg is not None:
            return

        latest_checkpoint = get_latest_checkpoint_path()
        try:
            if latest_checkpoint is not None:
                self.load_checkpoint(str(latest_checkpoint), self.device)
            else:
                self.load_pretrained("gpt2", self.device)
        except Exception as exc:
            self.last_error = str(exc)
            raise

    def generate(self, request: GenerateRequest) -> str:
        self.ensure_model_loaded()
        return generate_text(
            prompt=request.prompt,
            model=self.model,
            cfg=self.cfg,
            tokenizer=self.get_tokenizer(),
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
            top_k=request.top_k,
            device=self.device,
        )


runtime = ModelRuntime()


def get_latest_checkpoint_path() -> Path | None:
    if not CHECKPOINTS_DIR.exists():
        return None

    checkpoint_files = sorted(
        CHECKPOINTS_DIR.glob("*.pt"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    return checkpoint_files[0] if checkpoint_files else None


def clean_chat_reply(text: str) -> str:
    stop_markers = ("\nUser:", "\nSystem:", "\nAssistant:")
    end = len(text)
    for marker in stop_markers:
        marker_pos = text.find(marker)
        if marker_pos != -1:
            end = min(end, marker_pos)
    return text[:end].strip()


def iter_clean_reply_chunks(chunks):
    buffer = ""
    stop_markers = ("\nUser:", "\nSystem:", "\nAssistant:")
    lookbehind = max(len(marker) for marker in stop_markers)

    for chunk in chunks:
        if not chunk:
            continue
        buffer += chunk

        for marker in stop_markers:
            marker_pos = buffer.find(marker)
            if marker_pos != -1:
                if marker_pos > 0:
                    yield buffer[:marker_pos]
                return

        if len(buffer) > lookbehind:
            safe_text = buffer[:-lookbehind]
            if safe_text:
                yield safe_text
            buffer = buffer[-lookbehind:]

    if buffer:
        yield buffer


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield


app = FastAPI(title="GPT-2 Service", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    latest_checkpoint = get_latest_checkpoint_path()
    return {
        "status": "ok",
        "device": runtime.device,
        "source": runtime.source,
        "artifacts_dir": str(ARTIFACTS_DIR),
        "model_loaded": runtime.model is not None and runtime.cfg is not None,
        "latest_checkpoint": str(latest_checkpoint) if latest_checkpoint is not None else None,
        "last_error": runtime.last_error,
    }


@app.post("/load/pretrained")
def load_pretrained(request: LoadPretrainedRequest):
    runtime.load_pretrained(request.model_name, request.device)
    return {"status": "loaded", "source": runtime.source, "device": runtime.device}


@app.post("/load/checkpoint")
def load_checkpoint(request: LoadCheckpointRequest):
    try:
        runtime.load_checkpoint(request.checkpoint_path, request.device)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Checkpoint not found: {exc}") from exc

    return {"status": "loaded", "source": runtime.source, "device": runtime.device}


@app.post("/generate")
def generate(request: GenerateRequest):
    return {
        "text": runtime.generate(request),
        "source": runtime.source,
        "device": runtime.device,
    }


@app.post("/chat")
def chat(request: ChatRequest):
    prompt = format_chat_prompt(
        messages=[message.model_dump() for message in request.messages],
        system_prompt=request.system_prompt,
    )
    generated = runtime.generate(
        GenerateRequest(
            prompt=prompt,
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
            top_k=request.top_k,
        )
    )

    reply = generated[len(prompt) :].strip() if generated.startswith(prompt) else generated.strip()
    reply = clean_chat_reply(reply)
    return {
        "reply": reply,
        "full_text": generated,
        "source": runtime.source,
        "device": runtime.device,
    }


@app.post("/chat/stream")
def chat_stream(request: ChatRequest):
    runtime.ensure_model_loaded()

    prompt = format_chat_prompt(
        messages=[message.model_dump() for message in request.messages],
        system_prompt=request.system_prompt,
    )

    def event_stream():
        raw_chunks = stream_text(
            prompt=prompt,
            model=runtime.model,
            cfg=runtime.cfg,
            tokenizer=runtime.get_tokenizer(),
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
            top_k=request.top_k,
            device=runtime.device,
        )
        for chunk in iter_clean_reply_chunks(raw_chunks):
            yield chunk

    return StreamingResponse(event_stream(), media_type="text/plain; charset=utf-8")
