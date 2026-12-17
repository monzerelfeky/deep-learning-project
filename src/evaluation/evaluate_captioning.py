"""
Score a trained caption checkpoint on the validation or test split (Task 2.2 evaluation).

    python -m src.evaluation.evaluate_captioning --checkpoint checkpoints/captioning/transformer_resnet18/best_model.pt
    python -m src.evaluation.evaluate_captioning --checkpoint <best_model.pt> --split val --beam-size 5

Captions come straight from the images through the frozen encoder (no feature
cache), so this checks the full inference path end to end. The metrics are the
ones used in training: BLEU-1..4, METEOR (needs Java), ROUGE-L, CIDEr-D and the
diversity scores, against all reference captions of each image.
"""

import argparse
import json
import time
from pathlib import Path
from typing import Callable, List, Sequence

from src.data.caption_data import collect_captions
from src.evaluation.caption_metrics import caption_metrics

CaptionFn = Callable[[List], List[str]]


def caption_split(caption_fn: CaptionFn, images: Sequence, batch_size: int = 64) -> List[str]:
    """Run any image -> caption function over a split in batches."""
    captions = []
    for start in range(0, len(images), batch_size):
        captions.extend(caption_fn(list(images[start:start + batch_size])))
        done = min(start + batch_size, len(images))
        if done % (batch_size * 20) == 0 or done == len(images):
            print(f"  {done}/{len(images)} images captioned", flush=True)
    return captions


def evaluate_split(caption_fn: CaptionFn, split: str = "test", batch_size: int = 64,
                   meteor: bool = True, limit: int = None):
    """
    Caption one split with caption_fn and score it. Returns (metrics, rows).

    caption_fn takes a list of PIL images and returns one caption each, so the
    same evaluation serves our checkpoints and any external captioner.
    """
    from src.data.splitting import load_partitions

    partitions = load_partitions()
    data = partitions[split]
    if limit:
        data = data.select(range(min(limit, len(data))))
    references = collect_captions(data)
    train_captions = [c for image in collect_captions(partitions["train"]) for c in image]

    started = time.time()
    hypotheses = caption_split(caption_fn, data["image"], batch_size)
    metrics = caption_metrics(hypotheses, references, meteor=meteor, train_captions=train_captions)
    metrics.update(split=split, images=len(hypotheses), seconds=round(time.time() - started, 1))
    rows = [{"file_name": f, "generated": h, "references": r}
            for f, h, r in zip(data["file_name"], hypotheses, references)]
    return metrics, rows


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate a caption checkpoint on a CUB split.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--beam-size", type=int, default=None, help="override the saved decoding")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--no-meteor", action="store_true", help="skip METEOR (it needs Java)")
    parser.add_argument("--limit", type=int, default=None, help="score only the first N images (smoke test)")
    parser.add_argument("--out", default=None, help="folder for metrics and predictions "
                                                    "(default: next to the checkpoint)")
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    from src.inference.captioner import Captioner

    captioner = Captioner.from_checkpoint(args.checkpoint, args.device)
    metrics, rows = evaluate_split(lambda images: captioner.caption_batch(images, beam_size=args.beam_size),
                                   args.split, args.batch_size, not args.no_meteor, args.limit)
    metrics["checkpoint"] = args.checkpoint
    metrics["decoding"] = dict(captioner.decoding, **({"beam_size": args.beam_size} if args.beam_size else {}))

    out_dir = Path(args.out) if args.out else Path(args.checkpoint).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"eval_{args.split}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out_dir / f"eval_{args.split}_predictions.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")

    print(f"\n{args.split.upper()} ({metrics['images']} images): "
          f"BLEU-1 {metrics['bleu1']:.3f} BLEU-4 {metrics['bleu4']:.3f} | "
          f"METEOR {metrics.get('meteor', float('nan')):.3f} | ROUGE-L {metrics['rouge_l']:.3f} | "
          f"CIDEr-D {metrics['cider']:.3f} | unique {metrics['unique_pct']:.1f}%")
    print(f"Saved to {out_dir}")
    return metrics


if __name__ == "__main__":
    main()
