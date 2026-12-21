"""Fine-tunes TrOCR on the crops from make_trocr_dataset.py.

    python tools/train_trocr.py

Trains on dataset/trocr/train, checks the character error rate on
dataset/trocr/val after every epoch, and saves the best epoch to
models/trocr-dd1380. To use it:

    $env:TROCR_MODEL="models/trocr-dd1380"

TROCR_BASE picks the starting checkpoint, TROCR_EPOCHS the number of epochs,
TROCR_OUT the folder name under models/ (so an older model isn't overwritten),
TROCR_FREEZE_DECODER=1 trains the image encoder only.
"""
import csv
import math
import os
import random
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
from transformers import TrOCRProcessor, VisionEncoderDecoderModel, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "dataset" / "trocr"
OUT_DIR = ROOT / "models" / os.environ.get("TROCR_OUT", "trocr-dd1380")
BASE = os.environ.get("TROCR_BASE", "microsoft/trocr-base-handwritten")
EPOCHS = int(os.environ.get("TROCR_EPOCHS", "15"))
# TROCR_FREEZE_DECODER=1 trains only the image encoder: the text decoder keeps its
# general English and can't memorize the training cards' phrases as easily.
FREEZE_DECODER = os.environ.get("TROCR_FREEZE_DECODER", "") == "1"
BATCH = 8
LR = 3e-5
SEED = 1380

# Small, realistic distortions: phone angle, lighting, focus.
AUGMENT = transforms.Compose([
    transforms.RandomApply([transforms.RandomAffine(degrees=3, translate=(0.02, 0.05), scale=(0.9, 1.05),
                                                    shear=5, fill=255)], p=0.8),
    transforms.RandomApply([transforms.ColorJitter(brightness=0.3, contrast=0.3)], p=0.5),
    transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.1, 1.0))], p=0.3),
])


def load(part: str) -> list[tuple[Path, str]]:
    folder = DATA_DIR / part
    with (folder / "labels.csv").open(encoding="utf-8") as f:
        return [(folder / row["image"], row["text"]) for row in csv.DictReader(f)]


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def to_tensors(processor, items, augment: bool):
    images = [Image.open(path).convert("RGB") for path, _ in items]
    if augment:
        images = [AUGMENT(image) for image in images]
    pixels = processor(images=images, return_tensors="pt").pixel_values
    labels = processor.tokenizer([text for _, text in items], padding=True, return_tensors="pt").input_ids
    labels[labels == processor.tokenizer.pad_token_id] = -100
    return pixels, labels


# Character error rate and exact-match rate, read the same way the backend reads (greedy is close enough here).
def evaluate(model, processor, items, device) -> tuple[float, float]:
    model.eval()
    errors = chars = exact = 0
    with torch.no_grad():
        for i in range(0, len(items), BATCH):
            chunk = items[i:i + BATCH]
            pixels = processor(images=[Image.open(p).convert("RGB") for p, _ in chunk],
                               return_tensors="pt").pixel_values.to(device)
            texts = processor.batch_decode(model.generate(pixels, max_new_tokens=48), skip_special_tokens=True)
            for (_, truth), read in zip(chunk, texts):
                truth, read = truth.strip().upper(), read.strip().upper()
                errors += edit_distance(truth, read)
                chars += len(truth)
                exact += truth == read
    model.train()
    return errors / max(1, chars), exact / max(1, len(items))


def main() -> None:
    random.seed(SEED)
    torch.manual_seed(SEED)
    train, val = load("train"), load("val")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"{len(train)} train crops, {len(val)} val crops, {EPOCHS} epochs on {device}")

    processor = TrOCRProcessor.from_pretrained(BASE)
    model = VisionEncoderDecoderModel.from_pretrained(BASE).to(device)
    # Labels start after the decoder's start token, the same way the model generates.
    model.config.decoder_start_token_id = (getattr(model.config, "decoder_start_token_id", None)
                                           or model.generation_config.decoder_start_token_id)
    model.config.pad_token_id = processor.tokenizer.pad_token_id

    if FREEZE_DECODER:
        for param in model.decoder.parameters():
            param.requires_grad = False
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"training {sum(p.numel() for p in trainable) / 1e6:.0f}M of "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.0f}M parameters"
          + (" (decoder frozen)" if FREEZE_DECODER else ""))
    optimizer = torch.optim.AdamW(trainable, lr=LR, weight_decay=0.01)
    steps = EPOCHS * math.ceil(len(train) / BATCH)
    scheduler = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
    use_amp = device == "cuda"

    best_cer, _ = evaluate(model, processor, val, device)
    print(f"before training: val CER {best_cer:.1%}")
    model.train()
    for epoch in range(1, EPOCHS + 1):
        random.shuffle(train)
        total = 0.0
        for i in range(0, len(train), BATCH):
            pixels, labels = to_tensors(processor, train[i:i + BATCH], augment=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss = model(pixel_values=pixels.to(device), labels=labels.to(device)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total += loss.item()

        cer, exact = evaluate(model, processor, val, device)
        mark = ""
        if cer < best_cer:
            best_cer = cer
            model.save_pretrained(OUT_DIR)
            processor.save_pretrained(OUT_DIR)
            mark = "  saved"
        batches = math.ceil(len(train) / BATCH)
        print(f"epoch {epoch:>2}: loss {total / batches:.3f}, val CER {cer:.1%}, exact {exact:.1%}{mark}")

    if OUT_DIR.exists():
        print(f"\nBest val CER {best_cer:.1%}, saved to {OUT_DIR.relative_to(ROOT)}")
    else:
        print("\nNo epoch beat the starting model, nothing saved.")


if __name__ == "__main__":
    main()
