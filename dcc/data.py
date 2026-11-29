"""Datasets: rendered XQuAD passages and ThaiOCRBench (real Thai images).

Every dataset directory holds one `<lang>.json` per language with records
    {sample_id, language, question, answer, context, image}
where `image` is a path relative to that directory.
"""
import json
import urllib.request
from pathlib import Path

from .config import CHAR_WRAP_LANGS, FONT_DIR, FONTS, RENDER, XQUAD_URL


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def load_ids(path):
    return list(load_json(path))


# ----------------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------------
def font_path(lang, font_dir=FONT_DIR):
    path = Path(font_dir) / FONTS[lang]
    if not path.exists():
        raise FileNotFoundError(
            f"Font {path} not found. Run `bash fonts/download_fonts.sh` first.")
    return path


def render_passage(text, out_path, lang, font_file):
    """Render `text` black on white with greedy line wrapping. Thai and Chinese
    wrap by character, other languages by word."""
    from PIL import Image, ImageDraw, ImageFont

    width, padding = RENDER["width"], RENDER["padding"]
    font_size = RENDER["font_size"]
    font = ImageFont.truetype(str(font_file), font_size)

    by_char = lang in CHAR_WRAP_LANGS
    units = list(text) if by_char else text.split()
    sep = "" if by_char else " "

    lines, current = [], ""
    draw = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    for u in units:
        test = current + sep + u if (current and not by_char) else current + u
        left, _, right, _ = draw.textbbox((0, 0), test, font=font)
        if right - left > width - 2 * padding:
            if current:
                lines.append(current)
            current = u
        else:
            current = test
    if current:
        lines.append(current)

    line_height = font_size + RENDER["line_gap"]
    img = Image.new("RGB", (width, len(lines) * line_height + 2 * padding), color="white")
    draw = ImageDraw.Draw(img)
    for i, line in enumerate(lines):
        draw.text((padding, padding + i * line_height), line, fill="black", font=font)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


# ----------------------------------------------------------------------------
# XQuAD
# ----------------------------------------------------------------------------
def download_xquad(lang, cache_dir):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"xquad.{lang}.json"
    if not path.exists():
        url = XQUAD_URL.format(lang=lang)
        print(f"[DATA] downloading {url}")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            path.write_bytes(r.read())
    return path


def iter_xquad(raw):
    """Yield (sample_id, context, question, answer) in file order."""
    for article in raw["data"]:
        for paragraph in article["paragraphs"]:
            for qa in paragraph["qas"]:
                answer = qa["answers"][0]["text"] if qa["answers"] else ""
                yield qa["id"], paragraph["context"], qa["question"], answer


def prepare_xquad(lang, out_dir, keep_ids, font_dir=FONT_DIR):
    """Render the passages of the items in `keep_ids` and write `<lang>.json`."""
    out_dir = Path(out_dir)
    raw = load_json(download_xquad(lang, out_dir / "_xquad_cache"))
    keep = set(keep_ids)
    font_file = font_path(lang, font_dir)
    records = []
    for sid, context, question, answer in iter_xquad(raw):
        if sid not in keep:
            continue
        rel = Path(f"images_{lang}") / f"{sid}.png"
        if not (out_dir / rel).exists():
            render_passage(context, out_dir / rel, lang, font_file)
        records.append({"sample_id": sid, "language": lang, "question": question,
                        "answer": answer, "context": context, "image": str(rel)})
    save_json(records, out_dir / f"{lang}.json")
    print(f"[DATA] {lang}: {len(records)} items -> {out_dir / f'{lang}.json'}")
    return records


# ----------------------------------------------------------------------------
# ThaiOCRBench (scb10x/ThaiOCRBench, CC BY-SA 4.0)
# ----------------------------------------------------------------------------
THAIOCRBENCH_TASKS = ("Infographics", "Cognition VQA", "Diagram VQA")


def _first_answer(raw):
    """List-typed answers keep their first element."""
    import ast
    if isinstance(raw, str):
        s = raw.strip()
        if s.startswith("[") and s.endswith("]"):
            try:
                v = ast.literal_eval(s)
                if isinstance(v, list) and v:
                    return str(v[0]).strip()
            except (ValueError, SyntaxError):
                pass
        return s
    if isinstance(raw, list) and raw:
        return str(raw[0]).strip()
    return None


def prepare_thaiocrbench(out_dir, tasks=THAIOCRBENCH_TASKS, max_side=1024):
    """Export the short-answer VQA tasks (634 items). Images are downscaled so
    the long side is at most `max_side` pixels."""
    from datasets import load_dataset
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    out_dir = Path(out_dir)
    ds = load_dataset("scb10x/ThaiOCRBench", split="test")
    records = []
    for row in ds:
        if row["Task"] not in tasks:
            continue
        sid, answer = row["Id"], _first_answer(row["answer"])
        if not sid or answer is None:
            continue
        rel = Path("images_th") / f"{sid}.png"
        dst = out_dir / rel
        if not dst.exists():
            img = row["image"].convert("RGB")
            w, h = img.size
            scale = max_side / max(w, h)
            if scale < 1.0:
                img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
            dst.parent.mkdir(parents=True, exist_ok=True)
            img.save(dst)
        records.append({"sample_id": sid, "language": "th", "question": row["question"],
                        "answer": answer, "context": "", "image": str(rel),
                        "task": row["Task"]})
    save_json(records, out_dir / "th.json")
    print(f"[DATA] ThaiOCRBench: {len(records)} items -> {out_dir / 'th.json'}")
    return records


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def load_samples(data_dir, lang, ids=None):
    """Records of `<data_dir>/<lang>.json` with absolute image paths,
    optionally restricted to `ids` (kept in file order)."""
    data_dir = Path(data_dir)
    records = load_json(data_dir / f"{lang}.json")
    if ids is not None:
        keep = set(ids)
        records = [r for r in records if r["sample_id"] in keep]
    for r in records:
        r["image_path"] = str(data_dir / r["image"])
    return records
