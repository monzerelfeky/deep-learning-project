"""
Train an image-captioning decoder on top of a frozen encoder (Task 2.2).

    python -m src.training.train_captioning --config configs/captioning.yaml
    python -m src.training.train_captioning --config configs/captioning.yaml \
        --set decoder.type=lstm --run-name lstm_scratch_v3

Pipeline:
1. Cleaned captions per image (src.data.captions) and a vocabulary built from
   the training captions only.
2. Frozen-encoder grid features, computed once and cached
   (src.data.caption_data).
3. Teacher-forced training with label-smoothed cross-entropy. Every epoch
   ends with greedy decoding of the validation set, and the best epoch by
   validation CIDEr-D is kept (early stopping).
4. Several decoding strategies (greedy, beam search ...) are compared on
   validation. The best one is used once on the test set and saved in the
   checkpoint, so inference uses the same strategy.

The saved checkpoint is self-contained (decoder, vocabulary, encoder
weights, decoding settings), so src.inference.captioner can caption any
image from this one file.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import torch
from torch import nn

from src.data.caption_data import (
    Vocabulary,
    build_training_pairs,
    cached_features,
    collect_captions,
    load_encoder,
)
from src.evaluation.caption_metrics import caption_metrics
from src.models.captioning import beam_search, build_decoder, doubly_stochastic_penalty, greedy_decode
from src.training.scst import CiderD, scst_epoch
from src.training.train_scratch_v3 import Tracker, load_config, lr_at, set_seed

HISTORY_FIELDS = ["epoch", "lr", "train_loss", "val_loss", "val_bleu1", "val_bleu4",
                  "val_rouge_l", "val_cider", "val_unique_pct", "epoch_seconds"]


# ---------------------------------------------------------------- helpers

def parameter_groups(model, weight_decay):
    """No weight decay on norms, biases, embeddings' position tables."""
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if parameter.ndim <= 1 or name.endswith("_pos"):
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0}]


def caption_loss(decoder, features, tokens, criterion, attention_reg):
    """Teacher forcing: predict tokens[:, 1:] from tokens[:, :-1]."""
    inputs, targets = tokens[:, :-1], tokens[:, 1:]
    logits, extras = decoder(decoder.encode(features), inputs)
    loss = criterion(logits.reshape(-1, logits.shape[-1]).float(), targets.reshape(-1))
    if attention_reg > 0 and "attention" in extras:
        loss = loss + attention_reg * doubly_stochastic_penalty(
            extras["attention"].float(), targets.ne(decoder.pad_id).float())
    return loss


@torch.no_grad()
def generate(decoder, features, vocab, strategy, batch_size=256):
    """Captions (strings) for features [N, R, C] with one decoding strategy."""
    captions = []
    for start in range(0, features.shape[0], batch_size):
        batch = features[start:start + batch_size].float()
        if strategy.get("beam_size", 1) > 1:
            ids = beam_search(decoder, batch, vocab.start_id, vocab.end_id,
                              beam_size=strategy["beam_size"],
                              length_penalty=strategy.get("length_penalty", 0.7),
                              no_repeat_ngram=strategy.get("no_repeat_ngram", 0),
                              banned_ids=vocab.banned_ids)
        else:
            ids = greedy_decode(decoder, batch, vocab.start_id, vocab.end_id,
                                banned_ids=vocab.banned_ids)
        captions.extend(vocab.decode(row) for row in ids.tolist())
    return captions


@torch.no_grad()
def teacher_forced_loss(decoder, features, image_index, tokens, criterion, batch_size=512):
    decoder.eval()
    total, count = 0.0, 0
    for start in range(0, tokens.shape[0], batch_size):
        idx = image_index[start:start + batch_size]
        batch_tokens = tokens[start:start + batch_size]
        loss = caption_loss(decoder, features[idx].float(), batch_tokens, criterion, 0.0)
        total += loss.item() * batch_tokens.shape[0]
        count += batch_tokens.shape[0]
    return total / max(1, count)


# ---------------------------------------------------------------- training

def main(argv=None):
    parser = argparse.ArgumentParser(description="Train a caption decoder on a frozen encoder.")
    parser.add_argument("--config", default="configs/captioning.yaml")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--max-steps", type=int, default=None, help="limit steps per epoch (smoke test)")
    parser.add_argument("--init-checkpoint", default=None,
                        help="start from this caption checkpoint (e.g. train.epochs=0 for SCST only)")
    args = parser.parse_args(argv)

    config = load_config(args.config, args.set)
    run_name = args.run_name or config["run_name"]
    enc_cfg, text_cfg, train_cfg = config["encoder"], config["text"], config["train"]
    evaluate_test = bool(train_cfg.get("evaluate_test", True))

    set_seed(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(config["output_dir"]) / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    import yaml
    with open(output_dir / "config.yaml", "w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False)

    # ---- data
    from src.data.splitting import load_partitions

    partitions = load_partitions()
    captions = {split: collect_captions(partitions[split]) for split in partitions}
    train_caption_list = [c for image in captions["train"] for c in image]
    vocab = Vocabulary.from_captions(train_caption_list, min_freq=text_cfg["min_freq"])
    vocab.save(output_dir / "vocab.json")
    max_words = text_cfg["max_words"]

    image_index, tokens, dropped = build_training_pairs(captions["train"], vocab, max_words)
    val_index, val_tokens, _ = build_training_pairs(captions["val"], vocab, max_words)
    print(f"Vocabulary {len(vocab)} words | {tokens.shape[0]} training captions "
          f"({dropped} longer than {max_words} words dropped)")

    views = {"train": tuple(enc_cfg["train_views"]), "val": ("center",)}
    if evaluate_test:
        views["test"] = ("center",)
    features = cached_features(enc_cfg["checkpoint"], partitions, enc_cfg["feature_cache"],
                               views, enc_cfg["image_size"], device=device)
    train_features = features["train"].to(device)                 # [N, V, R, C] fp16
    val_features = features["val"][:, 0].to(device)               # [N, R, C]
    num_views, num_regions, feature_dim = train_features.shape[1:]
    _, _, encoder_spec = load_encoder(enc_cfg["checkpoint"])

    image_index, tokens = image_index.to(device), tokens.to(device)
    val_index, val_tokens = val_index.to(device), val_tokens.to(device)

    # ---- model
    decoder = build_decoder(config["decoder"], len(vocab), max_words + 2,
                            feature_dim, num_regions).to(device)
    if args.init_checkpoint:
        init = torch.load(args.init_checkpoint, map_location=device, weights_only=False)
        if init["vocab"] != vocab.itos:
            raise ValueError("--init-checkpoint was trained with a different vocabulary.")
        decoder.load_state_dict(init["decoder_state_dict"])
        print(f"Initialised the decoder from {args.init_checkpoint}")
    num_params = sum(p.numel() for p in decoder.parameters())
    print(f"Decoder: {config['decoder']['type']} | {num_params:,} parameters | device {device}")

    optimizer = torch.optim.AdamW(parameter_groups(decoder, train_cfg["weight_decay"]),
                                  lr=train_cfg["lr"])
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad_id,
                                    label_smoothing=train_cfg["label_smoothing"])
    attention_reg = train_cfg["attention_reg"] if config["decoder"]["type"] == "lstm" else 0.0

    batch_size = train_cfg["batch_size"]
    steps_per_epoch = -(-tokens.shape[0] // batch_size)
    if args.max_steps:
        steps_per_epoch = min(steps_per_epoch, args.max_steps)
    total_steps = train_cfg["epochs"] * steps_per_epoch
    warmup_steps = train_cfg["warmup_epochs"] * steps_per_epoch

    tracker = Tracker(config, run_name)
    tracker.metrics({"num_parameters": num_params, "vocab_size": len(vocab)})
    history_path = output_dir / "history.csv"
    history_path.unlink(missing_ok=True)
    best = {"cider": -1.0, "epoch": 0}
    best_path = output_dir / "best_model.pt"
    generator = torch.Generator(device="cpu").manual_seed(config["seed"])
    step = 0

    def checkpoint_payload(metrics, epoch, decoding=None):
        return {
            "task": "captioning",
            "epoch": epoch,
            "decoder_state_dict": decoder.state_dict(),
            "decoder_config": config["decoder"],
            "vocab": vocab.itos,
            "max_words": max_words,
            "feature_dim": feature_dim,
            "num_regions": num_regions,
            "encoder_spec": encoder_spec,
            "image_size": enc_cfg["image_size"],
            "decoding": decoding or {"name": "greedy"},
            "val_metrics": metrics,
            "config": config,
        }

    try:
        for epoch in range(1, train_cfg["epochs"] + 1):
            started = time.time()
            decoder.train()
            order = torch.randperm(tokens.shape[0], generator=generator).to(device)
            view = torch.randint(num_views, (tokens.shape[0],), generator=generator).to(device)
            running, seen = 0.0, 0

            for i in range(steps_per_epoch):
                batch = order[i * batch_size:(i + 1) * batch_size]
                batch_features = train_features[image_index[batch], view[batch]].float()
                for group in optimizer.param_groups:
                    group["lr"] = lr_at(step, total_steps, warmup_steps,
                                        train_cfg["lr"], train_cfg["min_lr"])

                with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                    loss = caption_loss(decoder, batch_features, tokens[batch], criterion, attention_reg)

                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(decoder.parameters(), train_cfg["grad_clip"])
                scaler.step(optimizer)
                scaler.update()

                running += loss.item() * batch.shape[0]
                seen += batch.shape[0]
                step += 1

            val_loss = teacher_forced_loss(decoder, val_features, val_index, val_tokens, criterion)
            hypotheses = generate(decoder, val_features, vocab, {"name": "greedy"})
            metrics = caption_metrics(hypotheses, captions["val"])
            row = {
                "epoch": epoch, "lr": optimizer.param_groups[0]["lr"],
                "train_loss": running / max(1, seen), "val_loss": val_loss,
                "val_bleu1": metrics["bleu1"], "val_bleu4": metrics["bleu4"],
                "val_rouge_l": metrics["rouge_l"], "val_cider": metrics["cider"],
                "val_unique_pct": metrics["unique_pct"], "epoch_seconds": time.time() - started,
            }
            with open(history_path, "a", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=HISTORY_FIELDS)
                if file.tell() == 0:
                    writer.writeheader()
                writer.writerow(row)
            tracker.metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch)

            improved = metrics["cider"] > best["cider"]
            if improved:
                best = {"cider": metrics["cider"], "epoch": epoch}
                torch.save(checkpoint_payload(metrics, epoch), best_path)
            print(f"[{epoch:2d}/{train_cfg['epochs']}] train {row['train_loss']:.3f} | val loss "
                  f"{val_loss:.3f} | BLEU-4 {metrics['bleu4']:.3f} CIDEr {metrics['cider']:.3f} "
                  f"ROUGE-L {metrics['rouge_l']:.3f} | unique {metrics['unique_pct']:.0f}% | "
                  f"{row['epoch_seconds']:.0f}s{'  *' if improved else ''}", flush=True)
            print(f"      e.g. \"{hypotheses[0]}\"", flush=True)

            if epoch - best["epoch"] >= train_cfg["patience"]:
                print(f"Early stopping: no CIDEr-D gain for {train_cfg['patience']} epochs.")
                break

        if best["epoch"] == 0:      # no cross-entropy epochs (SCST from --init-checkpoint)
            metrics = caption_metrics(generate(decoder, val_features, vocab, {"name": "greedy"}),
                                      captions["val"])
            best = {"cider": metrics["cider"], "epoch": 0}
            torch.save(checkpoint_payload(metrics, 0), best_path)

        # ---- stage 2: self-critical sequence training on CIDEr-D
        scst_cfg = config.get("scst", {})
        if scst_cfg.get("enabled", False):
            checkpoint = torch.load(best_path, map_location=device, weights_only=False)
            decoder.load_state_dict(checkpoint["decoder_state_dict"])
            torch.save(checkpoint, output_dir / "best_xe_model.pt")
            print(f"\nSCST from epoch {best['epoch']} (val CIDEr-D {best['cider']:.3f})", flush=True)

            cider = CiderD(captions["train"])
            optimizer = torch.optim.AdamW(parameter_groups(decoder, train_cfg["weight_decay"]),
                                          lr=scst_cfg["lr"])
            scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
            xe_epochs = best["epoch"]
            scst_history = output_dir / "scst_history.csv"
            scst_history.unlink(missing_ok=True)
            last_gain = 0

            for epoch in range(1, scst_cfg["epochs"] + 1):
                started = time.time()
                order = torch.randperm(train_features.shape[0], generator=generator).to(device)
                stats = scst_epoch(decoder, optimizer, scaler, cider, train_features, order, vocab,
                                   scst_cfg["batch_size"], scst_cfg["num_samples"], train_cfg["grad_clip"],
                                   generator, device, max_steps=args.max_steps)
                hypotheses = generate(decoder, val_features, vocab, {"name": "greedy"})
                metrics = caption_metrics(hypotheses, captions["val"])
                row = {"scst_epoch": epoch, **stats, "val_bleu4": metrics["bleu4"],
                       "val_cider": metrics["cider"], "val_rouge_l": metrics["rouge_l"],
                       "val_unique_pct": metrics["unique_pct"], "epoch_seconds": time.time() - started}
                with open(scst_history, "a", newline="", encoding="utf-8") as file:
                    writer = csv.DictWriter(file, fieldnames=list(row))
                    if file.tell() == 0:
                        writer.writeheader()
                    writer.writerow(row)
                tracker.metrics({f"scst_{k}": v for k, v in row.items() if k != "scst_epoch"},
                                step=xe_epochs + epoch)

                improved = metrics["cider"] > best["cider"]
                if improved:
                    best = {"cider": metrics["cider"], "epoch": f"scst {epoch}"}
                    torch.save(checkpoint_payload(metrics, best["epoch"]), best_path)
                    last_gain = epoch
                print(f"[SCST {epoch:2d}/{scst_cfg['epochs']}] sample CIDEr {stats['sample_cider']:.3f} | "
                      f"val BLEU-4 {metrics['bleu4']:.3f} CIDEr {metrics['cider']:.3f} | unique "
                      f"{metrics['unique_pct']:.0f}% | {row['epoch_seconds']:.0f}s{'  *' if improved else ''}",
                      flush=True)
                print(f"      e.g. \"{hypotheses[0]}\"", flush=True)
                if epoch - last_gain >= scst_cfg["patience"]:
                    print(f"SCST early stopping after {scst_cfg['patience']} epochs without gain.")
                    break

        # ---- choose the decoding strategy on validation
        checkpoint = torch.load(best_path, map_location=device, weights_only=False)
        decoder.load_state_dict(checkpoint["decoder_state_dict"])
        print(f"\nBest epoch {best['epoch']} (val CIDEr-D {best['cider']:.3f}). Decoding strategies on val:")

        strategy_rows = []
        for strategy in config["decoding"]["strategies"]:
            started = time.time()
            hyps = generate(decoder, val_features, vocab, strategy)
            scores = caption_metrics(hyps, captions["val"])
            scores.update(strategy=strategy["name"], seconds=time.time() - started)
            strategy_rows.append(scores)
            print(f"  {strategy['name']:15s} BLEU-4 {scores['bleu4']:.3f} | CIDEr {scores['cider']:.3f} | "
                  f"ROUGE-L {scores['rouge_l']:.3f} | unique {scores['unique_pct']:.0f}% | "
                  f"len {scores['mean_length']:.1f}")

        chosen_row = max(strategy_rows, key=lambda r: r["cider"])
        chosen = next(s for s in config["decoding"]["strategies"] if s["name"] == chosen_row["strategy"])
        with open(output_dir / "val_decoding_strategies.json", "w", encoding="utf-8") as file:
            json.dump(strategy_rows, file, indent=2)

        final = checkpoint_payload(checkpoint["val_metrics"], best["epoch"], decoding=chosen)
        torch.save(final, best_path)
        print(f"Chosen decoding: {chosen['name']}")

        results = {"best_epoch": best["epoch"], "decoding": chosen, "num_parameters": num_params,
                   "decoder": config["decoder"]["type"], "encoder": encoder_spec["source"],
                   "val": chosen_row}

        # ---- test set, once
        if evaluate_test:
            test_features = features["test"][:, 0].to(device)
            hyps = generate(decoder, test_features, vocab, chosen)
            results["test"] = caption_metrics(hyps, captions["test"], meteor=config["decoding"]["meteor"],
                                              train_captions=train_caption_list)
            file_names = partitions["test"]["file_name"]
            with open(output_dir / "test_predictions.json", "w", encoding="utf-8") as file:
                json.dump([{"file_name": f, "generated": h, "references": r}
                           for f, h, r in zip(file_names, hyps, captions["test"])], file, indent=1)
            t = results["test"]
            print(f"\nTEST ({chosen['name']}): BLEU-1 {t['bleu1']:.3f} BLEU-4 {t['bleu4']:.3f} | "
                  f"METEOR {t.get('meteor', float('nan')):.3f} | ROUGE-L {t['rouge_l']:.3f} | "
                  f"CIDEr-D {t['cider']:.3f} | unique {t['unique_pct']:.1f}% | novel {t['novel_pct']:.1f}%")

        with open(output_dir / "final_metrics.json", "w", encoding="utf-8") as file:
            json.dump(results, file, indent=2)
        tracker.metrics({f"final_{split}_{k}": v for split in ("val", "test") if split in results
                         for k, v in results[split].items() if isinstance(v, (int, float))})
        for name in ("history.csv", "scst_history.csv", "final_metrics.json", "val_decoding_strategies.json",
                     "config.yaml", "vocab.json", "test_predictions.json"):
            tracker.artifact(output_dir / name)
        tracker.end()
    except BaseException:
        tracker.end(status="FAILED")
        raise

    return results


if __name__ == "__main__":
    main()
