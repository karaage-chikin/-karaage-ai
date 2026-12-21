"""Train KaraageGPT from random initialization on local, user-provided text."""
import argparse
import json
import random
from pathlib import Path

import torch

from ai_core.model import KaraageGPT
from ai_core.tokenizer import CharacterTokenizer

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "checkpoints"


def read_corpus(path: Path) -> str:
    if path.is_file():
        files = [path]
    else:
        files = sorted(path.glob("*.txt"))
    chunks = []
    for file in files:
        chunks.append(file.read_text(encoding="utf-8"))
    text = "\n".join(chunks).strip()
    if len(text) < 1000:
        raise ValueError(
            "学習テキストが少なすぎます。ai_core/data/ にUTF-8の.txtを追加してください（まずは数万文字以上を目安に）。"
        )
    return text


def get_batch(data, batch_size, block_size, device):
    max_start = len(data) - block_size - 1
    starts = torch.randint(max_start, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in starts])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in starts])
    return x.to(device), y.to(device)


def main():
    parser = argparse.ArgumentParser(description="Train KaraageGPT from scratch")
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print("Loading local training corpus...")
    corpus = read_corpus(args.data)
    tokenizer = CharacterTokenizer.train(corpus)
    ids = torch.tensor(tokenizer.encode(corpus), dtype=torch.long)
    split = int(len(ids) * 0.9)
    train_data, val_data = ids[:split], ids[split:]
    if len(val_data) <= args.block_size:
        raise ValueError("Validation data is too short")

    model = KaraageGPT(
        tokenizer.vocab_size, args.block_size, args.width, args.layers, args.heads
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Characters: {len(corpus):,} | Vocabulary: {tokenizer.vocab_size:,}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Training steps: {args.steps:,}")

    for step in range(1, args.steps + 1):
        model.train()
        xb, yb = get_batch(train_data, args.batch_size, args.block_size, device)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % 100 == 0:
            model.eval()
            with torch.no_grad():
                vx, vy = get_batch(val_data, min(args.batch_size, 8), args.block_size, device)
                _, val_loss = model(vx, vy)
            print(f"step {step:5d}/{args.steps} | train loss {loss.item():.4f} | val loss {val_loss.item():.4f}")

    checkpoint = {
        "model": model.cpu().state_dict(),
        "tokenizer": tokenizer.to_dict(),
        "config": {
            "block_size": args.block_size, "width": args.width,
            "layers": args.layers, "heads": args.heads,
            "vocab_size": tokenizer.vocab_size
        },
        "training": {"steps": args.steps, "characters": len(corpus), "seed": args.seed}
    }
    torch.save(checkpoint, OUTPUT_DIR / "karaage-gpt.pt")
    print(f"Saved: {OUTPUT_DIR / 'karaage-gpt.pt'}")
    print("学習完了。次は python -m ai_core.chat で生成を試せます。")


if __name__ == "__main__":
    main()
