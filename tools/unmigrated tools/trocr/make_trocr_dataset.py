"""Builds TrOCR training crops from the labeled cards.

    python tools/make_trocr_dataset.py path/to/front_source.json path/to/photos [more/photos ...]

Back photos (_Back_ in the name) use scan-pipeline/back_source.json.

For every truth file in dataset/truth, aligns its photo and saves every text
field as the same whole-field image the TrOCR backend reads, with its truth
text. Blank fields are kept with an empty label so the model learns to return
nothing for an empty box, capped at BLANK_RATIO per filled field so it isn't
biased toward blank.

Cards are split by card number (#38_Front_Case1 and _Case2 go together),
never by field, so test scores come from handwriting the model hasn't seen:
about 70% train, 10% val (picks the best epoch), 20% test. A card number's
part is fixed by the number itself, so adding cards never reshuffles the
split. Test photos are copied to dataset/trocr/test_photos (backs to
test_photos_back) for eval_cli.py.
"""
import csv
import hashlib
import json
import os
import random
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCAN_PIPELINE_DIR = ROOT / "scan-pipeline"
sys.path.insert(0, str(SCAN_PIPELINE_DIR))

from extract_fields import crop, get_field_boxes  # noqa: E402
from image_transform import warp_to_source  # noqa: E402
from pipeline import get_model, ocr_page  # noqa: E402
from scan_card import scan  # noqa: E402
from pipeline import get_source, side_of  # noqa: E402
from trocr_backend import field_image  # noqa: E402

TRUTH_DIR = ROOT / "dataset" / "truth"
OUT_DIR = ROOT / "dataset" / "trocr"
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".heic", ".heif"}
TEST, VAL = 0.2, 0.1
# Leave one scenario out: TROCR_HOLDOUT_CASE=3 keeps every Case3 card out of
# training, tests on Case3 cards from test card numbers (new writer, new content)
# and copies the other cases of those numbers to test_seen_photos (new writer,
# content seen in training), so the two can be compared with the same model.
HOLDOUT_CASE = os.environ.get("TROCR_HOLDOUT_CASE", "")
BLANK_RATIO = 1.0
SEED = 1380


# HEIC photos are converted to JPEG bytes, since OpenCV can't read them.
def read_image_bytes(path: Path) -> bytes:
    if path.suffix.lower() not in {".heic", ".heif"}:
        return path.read_bytes()
    import io
    import pillow_heif
    from PIL import Image

    pillow_heif.register_heif_opener()
    buffer = io.BytesIO()
    with Image.open(path) as image:
        image.convert("RGB").save(buffer, format="JPEG", quality=95)
    return buffer.getvalue()


# Same steps as the pipeline, stopping after the warp, so crops match what the backend reads.
def align(source: dict, raw_bytes: bytes) -> np.ndarray:
    scan_bytes = scan(raw_bytes)
    scan_img = cv2.imdecode(np.frombuffer(scan_bytes, np.uint8), cv2.IMREAD_COLOR)
    target = ocr_page(get_model(), scan_bytes)
    return warp_to_source(scan_img, source, target)


def find_photo(photos: list[Path], name: str) -> Path | None:
    for path in photos:
        if path.name == name:
            return path
    for path in photos:
        if path.stem == Path(name).stem and path.suffix.lower() in IMAGE_TYPES:
            return path
    return None


def card_number(truth_file: Path) -> str:
    return truth_file.name.split("_")[0]


# Each card number's part depends only on the number itself, so adding cards
# never moves an existing card between train, val and test.
def part_of(number: str) -> str:
    bucket = int(hashlib.sha256(f"{SEED}:{number}".encode()).hexdigest(), 16) % 1000 / 1000
    return "test" if bucket < TEST else "val" if bucket < TEST + VAL else "train"


def case_of(photo: Path) -> str:
    match = re.search(r"_case(\d+)", photo.stem, re.IGNORECASE)
    return match.group(1) if match else ""


# Where a photo goes: train, val, test, test_seen, or skip (holdout case on a train/val writer).
def destination(part: str, photo: Path) -> str:
    if not HOLDOUT_CASE:
        return part
    held_out = case_of(photo) == HOLDOUT_CASE
    if part == "test":
        return "test" if held_out else "test_seen"
    return "skip" if held_out else part


def split_cards(numbers: set[str]) -> dict[str, str]:
    return {n: part_of(n) for n in numbers}


def main(source_path: str, *photo_dirs: str) -> None:
    templates = {"front": json.loads(Path(source_path).read_text())}
    photos = [p for d in photo_dirs for p in Path(d).iterdir()]
    photos_dir = " or ".join(photo_dirs)
    truth_files = sorted(TRUTH_DIR.glob("*.truth.json"))
    if not truth_files:
        sys.exit(f"No truth files in {TRUTH_DIR}")
    split = split_cards({card_number(t) for t in truth_files})
    rng = random.Random(SEED)

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    for name in ("train", "val", "test_photos") + (("test_seen_photos",) if HOLDOUT_CASE else ()):
        (OUT_DIR / name).mkdir(parents=True)

    rows = defaultdict(list)
    for truth_file in truth_files:
        truth = json.loads(truth_file.read_text())
        photo = find_photo(photos, truth["image"])
        if photo is None:
            print(f"skip {truth['image']}: photo not found in {photos_dir}")
            continue
        part = destination(split[card_number(truth_file)], photo)
        side = side_of(photo.name) or "front"
        if part == "skip":
            print(f"{photo.name}: held-out Case{HOLDOUT_CASE}, not used")
            continue
        if part in ("test", "test_seen"):
            folder = OUT_DIR / (f"{part}_photos" + ("_back" if side == "back" else ""))
            folder.mkdir(exist_ok=True)
            shutil.copy2(photo, folder / photo.name)
            print(f"{photo.name}: {part} ({side})")
            continue

        try:
            if side not in templates:
                templates[side] = get_source(side)
            source = templates[side]
            boxes = get_field_boxes(source)
            aligned = align(source, read_image_bytes(photo))
        except Exception as err:
            print(f"skip {photo.name}: alignment failed: {err}")
            continue
        fields = [(k, " ".join(v.split())) for k, v in truth["fields"].items() if k in boxes]
        filled = [(k, v) for k, v in fields if v]
        blank = [(k, v) for k, v in fields if not v]
        blank = rng.sample(blank, min(len(blank), round(len(filled) * BLANK_RATIO)))
        for key, text in filled + blank:
            image = field_image(crop(aligned, boxes[key]))
            if image is None:
                continue
            name = f"{photo.stem}__{key}.png"
            cv2.imwrite(str(OUT_DIR / part / name), image)
            rows[part].append({"image": name, "text": text, "card": photo.stem, "field": key})
        print(f"{photo.name}: {part}, {len(filled)} filled + {len(blank)} blank")

    for part in ("train", "val"):
        with (OUT_DIR / part / "labels.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["image", "text", "card", "field"])
            writer.writeheader()
            writer.writerows(rows[part])

    cards = defaultdict(set)
    for number, part in split.items():
        cards[part].add(number)
    for part in ("train", "val"):
        n_blank = sum(1 for r in rows[part] if not r["text"])
        print(f"{part}: {len(rows[part])} crops ({len(rows[part]) - n_blank} filled, {n_blank} blank), "
              f"{len(cards[part])} card numbers")
    print(f"test: {len(cards['test'])} card numbers in {(OUT_DIR / 'test_photos').relative_to(ROOT)}")
    if HOLDOUT_CASE:
        print(f"  holding out Case{HOLDOUT_CASE}: test_photos has only Case{HOLDOUT_CASE} (unseen content), "
              f"test_seen_photos the other cases of the same card numbers (seen content)")


if __name__ == "__main__":
    main(sys.argv[1], *sys.argv[2:])
