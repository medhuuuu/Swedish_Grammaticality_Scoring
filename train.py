"""Fine-tune a Swedish encoder to score grammaticality between 0 and 1.

Examples (run from the repo root, on a GPU):
    python train.py --data synthetic --run kbbert_d1
    python train.py --data dalaj --run kbbert_d2
    python train.py --data synthetic dalaj --run kbbert_d4

Optional: --rank-weight adds a pairwise ranking loss inside each batch.

The model gets one output (a logit) and learns the score with binary cross-entropy on soft targets,
so sigmoid(logit) is the predicted score and always lies between 0 and 1.
Every run trains for the same number of steps, so datasets of different sizes get the same budget.
Saves the model, tokenizer and train_config.json to models/<run>/.
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from src.data import load_training_data

ROOT = Path(__file__).resolve().parent


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def batches_forever(loader):
    while True:  # a new pass reshuffles with the loader's seeded generator
        yield from loader


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", nargs="+", default=["synthetic"], choices=["synthetic", "dalaj", "scala"])
    ap.add_argument("--run", required=True, help="name of the run; the model goes to models/<run>/")
    ap.add_argument("--model-name", default="KBLab/bert-base-swedish-cased")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--warmup", type=float, default=0.06, help="share of steps used for warmup")
    ap.add_argument("--max-length", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rank-weight", type=float, default=0.0,
                    help="weight of an extra pairwise ranking loss (0 = off)")
    ap.add_argument("--rank-margin", type=float, default=1.0,
                    help="logit margin a better-scored text should keep over a worse one")
    args = ap.parse_args()
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    rows, stats = load_training_data(args.data)
    print(f"Training data: {len(rows):,} texts {stats}")

    tok = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=1).to(device)

    def collate(batch):
        enc = tok([r["text"] for r in batch], padding=True, truncation=True,
                  max_length=args.max_length, return_tensors="pt")
        enc["scores"] = torch.tensor([r["score"] for r in batch], dtype=torch.float)
        return enc

    loader = DataLoader(rows, batch_size=args.batch_size, shuffle=True, collate_fn=collate,
                        generator=torch.Generator().manual_seed(args.seed), drop_last=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(args.warmup * args.steps), args.steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    loss_fn = torch.nn.BCEWithLogitsLoss()

    model.train()
    start, running = time.time(), []
    for step, batch in enumerate(batches_forever(loader), start=1):
        scores = batch.pop("scores").to(device)
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
            logits = model(**batch).logits.squeeze(-1)
        loss = loss_fn(logits.float(), scores)
        if args.rank_weight > 0:
            # Every pair in the batch whose gold scores differ by > 0.05 should be ordered the same
            # way by the logits, with a margin. This targets ranking (Spearman) directly.
            better = (scores[:, None] - scores[None, :]) > 0.05
            if better.any():
                gap = logits.float()[:, None] - logits.float()[None, :]
                loss = loss + args.rank_weight * torch.relu(args.rank_margin - gap)[better].mean()
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        running.append(loss.item())
        if step % 200 == 0 or step == args.steps:
            print(f"step {step:>5}/{args.steps}  loss {np.mean(running):.4f}  {time.time() - start:.0f}s", flush=True)
            running = []
        if step == args.steps:
            break

    out = ROOT / "models" / args.run
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    config = {**vars(args), "n_texts": len(rows), "data_stats": stats, "device": device,
              "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
              "train_seconds": round(time.time() - start)}
    (out / "train_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
