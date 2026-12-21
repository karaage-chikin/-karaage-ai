"""Run text generation using the locally trained KaraageGPT checkpoint."""
from pathlib import Path

import torch

from ai_core.model import KaraageGPT
from ai_core.tokenizer import CharacterTokenizer

CHECKPOINT = Path(__file__).resolve().parent / "checkpoints" / "karaage-gpt.pt"


def load_model():
    if not CHECKPOINT.exists():
        raise FileNotFoundError("モデルがありません。先に python -m ai_core.train を実行してください。")
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    try:
        saved = torch.load(CHECKPOINT, map_location=device, weights_only=True)
    except TypeError:
        saved = torch.load(CHECKPOINT, map_location=device)
    config = saved["config"]
    tokenizer = CharacterTokenizer.from_dict(saved["tokenizer"])
    model = KaraageGPT(**config).to(device)
    model.load_state_dict(saved["model"])
    model.eval()
    return model, tokenizer, device


def main():
    model, tokenizer, device = load_model()
    print("KaraageGPT local model. 終了するには /exit")
    while True:
        prompt = input("\nあなた: ").strip()
        if prompt == "/exit":
            break
        if not prompt:
            continue
        ids = tokenizer.encode(prompt)
        if not ids:
            print("AI: 入力に対応する文字がありません。")
            continue
        context = torch.tensor([ids], dtype=torch.long, device=device)
        output = model.generate(context, max_new_tokens=120)
        print("AI:", tokenizer.decode(output[0].tolist()[len(ids):]))


if __name__ == "__main__":
    main()
