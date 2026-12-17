"""
Benchmark our captioner against BLIP-base (Salesforce/blip-image-captioning-base),
zero-shot, on the same CUB test split and with the same metrics.

BLIP needs transformers 4.x, which conflicts with the hub/datasets versions of the
main environment, so the run is split in three stages:

    # 1. main env: write the test images + references to disk
    python -m src.evaluation.benchmark_blip export
    # 2. side env with transformers<5 (reuses the same torch): caption them
    python -m src.evaluation.benchmark_blip caption --prompt ""
    python -m src.evaluation.benchmark_blip caption --prompt "this bird has"
    # 3. main env: score every caption file with caption_metrics
    python -m src.evaluation.benchmark_blip score

Stage 2 imports nothing from the project's data stack, only torch, PIL and transformers.
"""

import argparse
import json
import time
from pathlib import Path

OUT = Path("outputs/benchmark")
CACHE = OUT / "cache"
MODEL_ID = "Salesforce/blip-image-captioning-base"


def slug(prompt: str) -> str:
    return "unconditional" if not prompt else "prompt_" + "_".join(prompt.lower().split())


def export(split: str):
    from src.data.caption_data import collect_captions
    from src.data.splitting import load_partitions

    partitions = load_partitions()
    data = partitions[split]
    image_dir = CACHE / split
    image_dir.mkdir(parents=True, exist_ok=True)
    references = collect_captions(data)
    rows = []
    for i, (image, name, refs) in enumerate(zip(data["image"], data["file_name"], references)):
        path = image_dir / f"{i:05d}.png"
        if not path.exists():
            image.convert("RGB").save(path)
        rows.append({"index": i, "file_name": name, "path": str(path), "references": refs})
    train_captions = [c for image in collect_captions(partitions["train"]) for c in image]
    (CACHE / f"{split}_manifest.json").write_text(json.dumps(rows))
    (CACHE / "train_captions.json").write_text(json.dumps(train_captions))
    print(f"exported {len(rows)} {split} images to {image_dir}")


def caption(split: str, prompt: str, batch_size: int, max_new_tokens: int, num_beams: int):
    import torch
    from PIL import Image
    from transformers import BlipForConditionalGeneration, BlipProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = BlipProcessor.from_pretrained(MODEL_ID)
    model = BlipForConditionalGeneration.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()

    rows = json.loads((CACHE / f"{split}_manifest.json").read_text())
    captions = []
    started = time.time()
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        images = [Image.open(r["path"]).convert("RGB") for r in batch]
        kwargs = {"text": [prompt] * len(images)} if prompt else {}
        inputs = processor(images=images, return_tensors="pt", **kwargs).to(device, model.dtype)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, num_beams=num_beams)
        captions.extend(processor.batch_decode(out, skip_special_tokens=True))
        done = start + len(batch)
        if done % (batch_size * 20) == 0 or done == len(rows):
            print(f"  {done}/{len(rows)} images captioned", flush=True)

    result = {
        "model": MODEL_ID, "prompt": prompt, "split": split, "num_beams": num_beams,
        "max_new_tokens": max_new_tokens, "seconds": round(time.time() - started, 1),
        "captions": [c.strip() for c in captions],
    }
    path = OUT / f"blip_{split}_{slug(prompt)}_captions.json"
    path.write_text(json.dumps(result, indent=1))
    print(f"wrote {path} ({result['seconds']} s)")


def score(split: str, meteor: bool):
    from src.evaluation.caption_metrics import caption_metrics

    rows = json.loads((CACHE / f"{split}_manifest.json").read_text())
    references = [r["references"] for r in rows]
    train_captions = json.loads((CACHE / "train_captions.json").read_text())
    summary = {}
    for path in sorted(OUT.glob(f"blip_{split}_*_captions.json")):
        run = json.loads(path.read_text())
        metrics = caption_metrics(run["captions"], references, meteor=meteor,
                                  train_captions=train_captions)
        metrics.update(model=run["model"], prompt=run["prompt"], num_beams=run["num_beams"],
                       images=len(run["captions"]), caption_seconds=run["seconds"],
                       examples=[{"file_name": r["file_name"], "generated": c,
                                  "reference": r["references"][0]}
                                 for r, c in list(zip(rows, run["captions"]))[:: max(1, len(rows) // 8)][:8]])
        summary[slug(run["prompt"])] = metrics
        print(path.name, {k: round(v, 4) for k, v in metrics.items() if isinstance(v, float)})
    out = OUT / f"blip_{split}_metrics.json"
    out.write_text(json.dumps(summary, indent=2))
    print(f"wrote {out}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("export")
    p.add_argument("--split", default="test")
    p = sub.add_parser("caption")
    p.add_argument("--split", default="test")
    p.add_argument("--prompt", default="")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=40)
    p.add_argument("--num-beams", type=int, default=3)
    p = sub.add_parser("score")
    p.add_argument("--split", default="test")
    p.add_argument("--no-meteor", action="store_true")
    args = parser.parse_args(argv)

    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "export":
        export(args.split)
    elif args.stage == "caption":
        caption(args.split, args.prompt, args.batch_size, args.max_new_tokens, args.num_beams)
    else:
        score(args.split, not args.no_meteor)


if __name__ == "__main__":
    main()
