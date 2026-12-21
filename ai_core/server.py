"""Local-only HTTP API for the self-trained KaraageGPT model."""
import os
from pathlib import Path

import torch
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from starlette.responses import StreamingResponse

from ai_core.chat import load_model

app = FastAPI(title="Karaage AI Local Engine", docs_url=None, redoc_url=None)
allowed = os.getenv("KARAAGE_ALLOWED_ORIGIN", "http://127.0.0.1:5500")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[allowed, "http://localhost:5500", "http://127.0.0.1:5500"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)
MODEL = None
TOKENIZER = None
DEVICE = None


class Message(BaseModel):
    role: str
    content: str = Field(max_length=3000)


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=12)
    systemPrompt: str = Field(default="", max_length=1000)


@app.on_event("startup")
def startup():
    global MODEL, TOKENIZER, DEVICE
    checkpoint = Path(__file__).resolve().parent / "checkpoints" / "karaage-gpt.pt"
    if checkpoint.exists():
        MODEL, TOKENIZER, DEVICE = load_model()


def verify_key(authorization: str | None):
    expected = os.getenv("KARAAGE_LOCAL_KEY", "")
    supplied = authorization.removeprefix("Bearer ").strip() if authorization else ""
    if not expected or not supplied or not __import__("hmac").compare_digest(expected, supplied):
        raise HTTPException(status_code=401, detail="ローカル接続キーが正しくありません")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": MODEL is not None, "engine": "KaraageGPT-from-scratch"}


@app.post("/api/chat")
def chat(payload: ChatRequest, authorization: str | None = Header(default=None)):
    verify_key(authorization)
    if MODEL is None:
        raise HTTPException(status_code=503, detail="モデル未学習です。先に python -m ai_core.train を実行してください。")
    if any(message.role not in {"user", "assistant"} for message in payload.messages):
        raise HTTPException(status_code=400, detail="Invalid role")
    if payload.messages[-1].role != "user":
        raise HTTPException(status_code=400, detail="最後のメッセージはuserにしてください")

    # This first tiny model is trained on plain text. Role markers provide a simple
    # dialogue format; they do not provide instruction-following ability by themselves.
    transcript = ""
    if payload.systemPrompt:
        transcript += "システム: " + payload.systemPrompt + "\n"
    for message in payload.messages:
        transcript += ("ユーザー: " if message.role == "user" else "Karaage AI: ") + message.content + "\n"
    transcript += "Karaage AI: "
    token_ids = TOKENIZER.encode(transcript)
    if not token_ids:
        raise HTTPException(status_code=400, detail="入力をトークン化できません")

    def stream():
        prompt = torch.tensor([token_ids], dtype=torch.long, device=DEVICE)
        with torch.no_grad():
            output = MODEL.generate(prompt, max_new_tokens=100, temperature=0.85, top_k=25)
        generated = TOKENIZER.decode(output[0].tolist()[len(token_ids):])
        # Stop if the model begins writing the next dialogue turn.
        for marker in ("\nユーザー:", "\nKaraage AI:"):
            if marker in generated:
                generated = generated.split(marker, 1)[0]
        import json
        # The frontend consumes newline-delimited server-sent events.
        for start in range(0, len(generated), 4):
            chunk = generated[start:start + 4]
            yield "data: " + json.dumps({"response": chunk}, ensure_ascii=False) + "\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")
