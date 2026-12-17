"""
Data for Task 2.2 (image captioning).

* Vocabulary: word <-> id mapping built from TRAINING captions only.
* Caption collection: the cleaned captions of every image (src.data.captions).
* Frozen-encoder features: the spec freezes the visual encoder, so its 7x7
  feature grid is computed ONCE per image and cached on disk. Decoder
  training then reads 49 x C region vectors instead of decoding JPEGs,
  which makes an epoch take seconds instead of minutes.

Training images get two cached views, the original and its horizontal
mirror. Mirroring is caption-safe: only 0.04% of training captions mention
left or right (docs/eda_findings.md, section 6).
"""

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Sequence

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data.captions import SPECIAL_TOKENS, build_vocabulary, clean_captions
from src.data.dataset import CUBDataset, dataset_fingerprint
from src.data.transforms import get_transforms

PAD, START, END, UNK = SPECIAL_TOKENS
VIEWS = ("center", "hflip")


# ------------------------------------------------------------- vocabulary

class Vocabulary:
    """Index-to-word list with encode/decode helpers."""

    def __init__(self, itos: Sequence[str]):
        if tuple(itos[:4]) != SPECIAL_TOKENS:
            raise ValueError(f"The vocabulary must start with {SPECIAL_TOKENS}.")
        self.itos = list(itos)
        self.stoi = {word: index for index, word in enumerate(self.itos)}
        self.pad_id, self.start_id, self.end_id, self.unk_id = range(4)

    @classmethod
    def from_captions(cls, captions, min_freq: int = 5) -> "Vocabulary":
        return cls(build_vocabulary(captions, min_freq=min_freq))

    def __len__(self) -> int:
        return len(self.itos)

    @property
    def banned_ids(self):
        """Tokens a decoder must never generate."""
        return (self.pad_id, self.start_id, self.unk_id)

    def encode(self, caption: str, max_words: int) -> List[int]:
        """<start> w1 ... wn <end>, padded to max_words + 2 ids."""
        words = caption.split()[:max_words]
        ids = [self.start_id] + [self.stoi.get(w, self.unk_id) for w in words] + [self.end_id]
        return ids + [self.pad_id] * (max_words + 2 - len(ids))

    def decode(self, ids: Sequence[int]) -> str:
        """Words up to the first <end>; special tokens are skipped."""
        words = []
        for index in ids:
            index = int(index)
            if index == self.end_id:
                break
            if index in (self.pad_id, self.start_id):
                continue
            words.append(self.itos[index])
        return " ".join(words)

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.itos), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "Vocabulary":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))


# ------------------------------------------------------------- captions

def collect_captions(hf_split) -> List[List[str]]:
    """Cleaned captions per image (reads only the text column, no images)."""
    return [clean_captions(description) for description in hf_split["description"]]


def build_training_pairs(captions: List[List[str]], vocab: Vocabulary, max_words: int):
    """
    One (image index, token ids) pair per training caption.

    Captions longer than max_words are DROPPED, not truncated: a truncated
    caption would teach the decoder to stop mid-sentence.
    Returns (image_index [P] int64, tokens [P, max_words + 2] int64, n_dropped).
    """
    image_index, tokens, dropped = [], [], 0
    for index, image_captions in enumerate(captions):
        for caption in image_captions:
            if len(caption.split()) > max_words:
                dropped += 1
                continue
            image_index.append(index)
            tokens.append(vocab.encode(caption, max_words))
    return torch.tensor(image_index), torch.tensor(tokens), dropped


# ------------------------------------------------------------- encoders

def load_encoder(checkpoint_path, device="cpu"):
    """
    Rebuild a trained classification encoder from its checkpoint.

    Supports Scratch CNN V3 checkpoints (train_scratch_v3.py) and ResNet18
    checkpoints (train_resnet18.py / train_resnet18_enhanced.py).
    Returns (encoder in eval mode with frozen weights, model_type, spec)
    where model_type selects the input normalization and spec is what a
    caption checkpoint stores to rebuild the same encoder later.
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    spec = {
        "architecture": checkpoint.get("architecture"),
        "config": checkpoint.get("config"),
        "model_state_dict": checkpoint["model_state_dict"],
        "source": str(checkpoint_path),
    }
    encoder, model_type = encoder_from_spec(spec)
    return encoder.to(device), model_type, spec


def encoder_from_spec(spec):
    state = spec["model_state_dict"]

    if spec.get("architecture") == "ScratchCNNEncoderV3":
        from src.training.train_scratch_v3 import build_model

        model = build_model(spec["config"])
        model_type = "scratch_cnn"
    elif any(key.startswith("encoder.backbone.") for key in state):
        from src.models.classifier import BirdClassifier
        from src.models.transfer import ResNet18Encoder

        model = BirdClassifier(ResNet18Encoder(pretrained=False), num_classes=200)
        model_type = "resnet18"
    else:
        raise ValueError(
            f"Unsupported encoder checkpoint {spec.get('source')}: expected a "
            "Scratch CNN V3 or ResNet18 classification checkpoint."
        )

    model.load_state_dict(state, strict=True)
    encoder = model.encoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    return encoder, model_type


# ------------------------------------------------------------- features

def grid_features(encoder: nn.Module, images: torch.Tensor) -> torch.Tensor:
    """[B, 3, H, W] -> [B, H'*W', C] region vectors (49 x 512 at 224 px)."""
    feature_map = encoder.forward_features(images)
    return feature_map.flatten(2).transpose(1, 2)


@torch.no_grad()
def extract_features(encoder, hf_split, model_type, views=VIEWS, image_size=224,
                     batch_size=64, device="cpu") -> torch.Tensor:
    """Frozen-encoder features of a split: [N, len(views), regions, C] float16."""
    dataset = CUBDataset(hf_split, transform=get_transforms(model_type, image_size, is_training=False))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    encoder.eval().to(device)
    use_amp = torch.device(device).type == "cuda"

    chunks = []
    for images, _ in loader:
        images = images.to(device)
        per_view = []
        for view in views:
            batch = torch.flip(images, dims=[3]) if view == "hflip" else images
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                per_view.append(grid_features(encoder, batch).half().cpu())
        chunks.append(torch.stack(per_view, dim=1))
    return torch.cat(chunks)


def _cache_key(encoder_checkpoint, hf_split, views, image_size) -> str:
    """Changes whenever the encoder weights, the split or the views change."""
    path = Path(encoder_checkpoint)
    stat = path.stat()
    identity = {
        "encoder": str(path.resolve()), "size": stat.st_size, "mtime": int(stat.st_mtime),
        "split": dataset_fingerprint(hf_split), "views": list(views), "image_size": image_size,
    }
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]


def cached_features(encoder_checkpoint, partitions: Dict, cache_dir, views_by_split: Dict,
                    image_size=224, device="cpu") -> Dict[str, torch.Tensor]:
    """
    Load or compute features for every split in views_by_split, e.g.
    {"train": ("center", "hflip"), "val": ("center",), "test": ("center",)}.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    encoder, model_type = None, None
    features = {}

    for split, views in views_by_split.items():
        key = _cache_key(encoder_checkpoint, partitions[split], views, image_size)
        path = cache_dir / f"{Path(encoder_checkpoint).parent.name}_{split}_{key}.pt"
        if path.exists():
            features[split] = torch.load(path, weights_only=True)
            print(f"[features] {split}: loaded {tuple(features[split].shape)} from {path.name}")
            continue
        if encoder is None:
            encoder, model_type, _ = load_encoder(encoder_checkpoint, device)
        print(f"[features] {split}: extracting {len(partitions[split])} images x {len(views)} views ...",
              flush=True)
        features[split] = extract_features(encoder, partitions[split], model_type, views,
                                           image_size, device=device)
        torch.save(features[split], path)

    return features
