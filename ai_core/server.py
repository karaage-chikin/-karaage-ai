"""Local inference API for Karaage AI's original experimental models."""
import base64
import io
import os
import hmac
import urllib.request
from pathlib import Path

import torch
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from starlette.responses import StreamingResponse
from PIL import Image

from ai_core.chat import load_model
from image_model.model import TinyDenoiser, sample

app = FastAPI(title="Karaage AI Engine", docs_url=None, redoc_url=None)
origins = [x.strip() for x in os.getenv("KARAAGE_ALLOWED_ORIGIN", "http://127.0.0.1:5500,http://localhost:5500,https://karaage-chikin.github.io").split(",") if x.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=False,
                   allow_methods=["GET", "POST"], allow_headers=["Authorization", "Content-Type"])
CHAT_MODEL = TOKENIZER = CHAT_DEVICE = None
IMAGE_MODEL = None
IMAGE_DEVICE = "cpu"
IMAGE_STEPS = 200


class Message(BaseModel):
    role: str
    content: str = Field(max_length=3000)


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=12)
    systemPrompt: str = Field(default="", max_length=1000)


class ImageRequest(BaseModel):
    count: int = Field(default=1, ge=1, le=4)
    steps: int = Field(default=40, ge=10, le=100)


def verify_key(authorization: str | None):
    expected = os.getenv("KARAAGE_LOCAL_KEY", "")
    supplied = authorization.removeprefix("Bearer ").strip() if authorization else ""
    if not expected or not supplied or not hmac.compare_digest(expected, supplied):
        raise HTTPException(status_code=401, detail="接続キーが正しくありません")


@app.on_event("startup")
def startup():
    global CHAT_MODEL, TOKENIZER, CHAT_DEVICE, IMAGE_MODEL, IMAGE_DEVICE, IMAGE_STEPS
    chat_checkpoint = Path(__file__).resolve().parent / "checkpoints" / "karaage-gpt.pt"
    if chat_checkpoint.exists():
        CHAT_MODEL, TOKENIZER, CHAT_DEVICE = load_model()
    image_checkpoint = Path(__file__).resolve().parents[1] / "image_model" / "checkpoints" / "karaage-ddpm.pt"
    checkpoint_url = os.getenv("KARAAGE_CHECKPOINT_URL", "").strip()
    if checkpoint_url and not image_checkpoint.exists():
        try:
            image_checkpoint.parent.mkdir(parents=True, exist_ok=True)
            request = urllib.request.Request(checkpoint_url, headers={"User-Agent": "KaraageAI/1.0"})
            with urllib.request.urlopen(request, timeout=180) as response, image_checkpoint.open("wb") as target:
                target.write(response.read())
            print("Downloaded image checkpoint from configured URL")
        except Exception as error:
            print("Image checkpoint download failed:", str(error))
    if image_checkpoint.exists():
        IMAGE_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        saved = torch.load(image_checkpoint, map_location=IMAGE_DEVICE, weights_only=False)
        IMAGE_MODEL = TinyDenoiser().to(IMAGE_DEVICE)
        if IMAGE_DEVICE == "cuda":
            IMAGE_MODEL = IMAGE_MODEL.to(memory_format=torch.channels_last)
        IMAGE_MODEL.load_state_dict(saved["model"])
        IMAGE_MODEL.eval()
        IMAGE_STEPS = int(saved.get("diffusion_steps", 200))


@app.get("/health")
def health():
    return {"status": "ok", "image_model_loaded": IMAGE_MODEL is not None,
            "image_model": "Karaage TinyDenoiser / unconditional DDIM",
            "image_device": IMAGE_DEVICE, "chat_model_loaded": CHAT_MODEL is not None}


@app.post("/api/image")
def generate_image(payload: ImageRequest, authorization: str | None = Header(default=None)):
    verify_key(authorization)
    if IMAGE_MODEL is None:
        raise HTTPException(status_code=503, detail="画像モデル未学習です。先に image_model.train を実行してください。")
    try:
        images = sample(IMAGE_MODEL, count=payload.count, steps=payload.steps,
                        diffusion_steps=IMAGE_STEPS, device=IMAGE_DEVICE)
        output = []
        for tensor in images:
            buffer = io.BytesIO()
            Image.fromarray((tensor.permute(1, 2, 0).numpy() * 255).round().astype("uint8")).save(buffer, format="PNG", optimize=False)
            output.append(base64.b64encode(buffer.getvalue()).decode("ascii"))
        return {"images": output, "width": 32, "height": 32, "steps": payload.steps,
                "kind": "unconditional", "note": "プロンプト非対応の実験モデルです"}
    except torch.cuda.OutOfMemoryError:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise HTTPException(status_code=503, detail="GPUメモリ不足です。生成枚数を1枚にして再試行してください。")


@app.post("/api/chat")
def chat(payload: ChatRequest, authorization: str | None = Header(default=None)):
    verify_key(authorization)
    if CHAT_MODEL is None:
        raise HTTPException(status_code=503, detail="文章モデル未学習です。")
    if any(message.role not in {"user", "assistant"} for message in payload.messages):
        raise HTTPException(status_code=400, detail="Invalid role")
    if payload.messages[-1].role != "user":
        raise HTTPException(status_code=400, detail="最後のメッセージはuserにしてください")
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
        import json
        prompt = torch.tensor([token_ids], dtype=torch.long, device=CHAT_DEVICE)
        with torch.inference_mode():
            output = CHAT_MODEL.generate(prompt, max_new_tokens=100, temperature=0.85, top_k=25)
        generated = TOKENIZER.decode(output[0].tolist()[len(token_ids):])
        for marker in ("\nユーザー:", "\nKaraage AI:"):
            if marker in generated:
                generated = generated.split(marker, 1)[0]
        for start in range(0, len(generated), 4):
            yield "data: " + json.dumps({"response": generated[start:start + 4]}, ensure_ascii=False) + "\n\n"
        yield "data: [DONE]\n\n"
    return StreamingResponse(stream(), media_type="text/event-stream")
