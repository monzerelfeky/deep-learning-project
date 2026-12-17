"""
Self-critical sequence training (SCST) for the caption decoder.

Cross-entropy training makes the decoder imitate the most frequent sentence
frames: "this bird has wings that are X and has a Y belly" is 8.4% of the
training captions but became more than half of the generated test captions.
SCST (Rennie et al., 2017) fine-tunes the decoder on the evaluation metric
itself. For each image the decoder samples K captions; a caption is
reinforced in proportion to how much its CIDEr-D beats the mean CIDEr-D of
the other K-1 samples (baseline of Luo, 2020, "A Better Variant of
Self-Critical Sequence Training"). A generic caption that every sample
shares earns no advantage, so the gradient pushes towards captions that are
specific to the image.

CiderD below reproduces pycocoevalcap's CIDEr-D exactly (Gaussian length
penalty, clipped counts, x10), but with document frequencies computed once
on the TRAINING references, the standard setup for SCST rewards.
"""

import math
from collections import Counter, defaultdict
from typing import Dict, List, Sequence

import numpy as np
import torch


def _ngrams(words: Sequence[str], n: int = 4) -> Counter:
    counts = Counter()
    for k in range(1, n + 1):
        for i in range(len(words) - k + 1):
            counts[tuple(words[i:i + k])] += 1
    return counts


class CiderD:
    """CIDEr-D with corpus document frequencies (same math as pycocoevalcap)."""

    def __init__(self, references: List[List[str]], n: int = 4, sigma: float = 6.0):
        self.n, self.sigma = n, sigma
        ref_counts = [[_ngrams(r.split(), n) for r in refs] for refs in references]
        document_frequency = defaultdict(float)
        for image_refs in ref_counts:
            for ngram in set(ng for counts in image_refs for ng in counts):
                document_frequency[ngram] += 1
        self.document_frequency = document_frequency
        self.ref_len = math.log(float(len(references)))
        # Reference vectors of the corpus images, computed once
        self.ref_vectors = [[self._vector(c) for c in image_refs] for image_refs in ref_counts]

    def _vector(self, counts: Counter):
        vec = [defaultdict(float) for _ in range(self.n)]
        norm = [0.0] * self.n
        length = 0
        for ngram, tf in counts.items():
            df = math.log(max(1.0, self.document_frequency.get(ngram, 0.0)))
            k = len(ngram) - 1
            vec[k][ngram] = float(tf) * (self.ref_len - df)
            norm[k] += vec[k][ngram] ** 2
            if k == 1:                      # pycocoevalcap counts length on bigrams
                length += tf
        return vec, [math.sqrt(x) for x in norm], length

    def _similarity(self, hyp, ref) -> float:
        (vec_h, norm_h, len_h), (vec_r, norm_r, len_r) = hyp, ref
        penalty = math.exp(-((len_h - len_r) ** 2) / (2 * self.sigma ** 2))
        total = 0.0
        for k in range(self.n):
            value = sum(min(v, vec_r[k].get(g, 0.0)) * vec_r[k].get(g, 0.0) for g, v in vec_h[k].items())
            if norm_h[k] != 0 and norm_r[k] != 0:
                value /= norm_h[k] * norm_r[k]
            total += value * penalty
        return total / self.n

    def score(self, hypothesis: str, image_index: int) -> float:
        """CIDEr-D of one caption against the references of a corpus image."""
        hyp = self._vector(_ngrams(hypothesis.split(), self.n))
        refs = self.ref_vectors[image_index]
        return 10.0 * sum(self._similarity(hyp, ref) for ref in refs) / len(refs)

    def score_batch(self, hypotheses: List[str], image_indices: Sequence[int]) -> np.ndarray:
        return np.array([self.score(h, int(i)) for h, i in zip(hypotheses, image_indices)])


@torch.no_grad()
def _draw(decoder, memory, start_id, end_id, banned_ids, temperature):
    """Sample token ids [N, T] autoregressively (no gradients, incremental)."""
    state = decoder.init_state(memory)
    tokens = torch.full((_rows(memory),), start_id, dtype=torch.long, device=_device(memory))
    finished = torch.zeros_like(tokens, dtype=torch.bool)
    ids = []
    for _ in range(decoder.max_len - 1):
        logits, state, _ = decoder.step(memory, state, tokens)
        logits = logits.float() / temperature
        logits[:, list(banned_ids)] = float("-inf")
        tokens = torch.distributions.Categorical(logits=logits).sample().masked_fill(finished, end_id)
        ids.append(tokens)
        finished = finished | tokens.eq(end_id)
        if finished.all():
            break
    return torch.stack(ids, 1)


def _rows(memory):
    return (memory["features"] if isinstance(memory, dict) else memory).shape[0]


def _device(memory):
    return (memory["features"] if isinstance(memory, dict) else memory).device


def sample_captions(decoder, features, start_id, end_id, num_samples, banned_ids, temperature=1.0):
    """
    Draw num_samples captions per image and their log-probabilities.

    1. Sample without gradients, step by step (cheap).
    2. Re-score the samples in ONE teacher-forced pass with gradients.
       Memory is linear in caption length; re-scoring the prefix at every
       sampling step with gradients is quadratic and does not fit a 6 GB GPU.

    The caller runs the decoder in eval mode, so both passes use the same
    distribution. Returns (ids [B*K, T], log_probs [B*K, T], mask [B*K, T]),
    mask = 1 up to and including <end>.
    """
    from src.models.captioning import _index_state

    batch, device = features.shape[0], features.device
    expand = torch.arange(batch, device=device).repeat_interleave(num_samples)
    memory = _index_state(decoder.encode(features), expand)

    ids = _draw(decoder, memory, start_id, end_id, banned_ids, temperature)

    inputs = torch.cat([torch.full_like(ids[:, :1], start_id), ids[:, :-1]], dim=1)
    logits, _ = decoder(memory, inputs)
    logits = logits.float() / temperature
    logits[..., list(banned_ids)] = float("-inf")
    log_probs = logits.log_softmax(dim=-1).gather(2, ids[..., None]).squeeze(-1)

    ended_before = torch.cumsum(ids.eq(end_id).long(), dim=1) - ids.eq(end_id).long()
    mask = ended_before.eq(0).float()
    return ids, log_probs, mask


def scst_loss(log_probs, mask, rewards: torch.Tensor, num_samples: int):
    """
    Policy-gradient loss with the leave-one-out baseline:
    advantage_i = r_i - mean(r_j, j != i) over the K samples of an image.
    """
    rewards = rewards.view(-1, num_samples)
    baseline = (rewards.sum(dim=1, keepdim=True) - rewards) / (num_samples - 1)
    advantage = (rewards - baseline).view(-1, 1)
    return -(advantage * log_probs * mask).sum() / mask.sum()


def scst_epoch(decoder, optimizer, scaler, cider: CiderD, train_features, image_order, vocab,
               batch_size, num_samples, grad_clip, generator, device, max_steps=None) -> Dict:
    """One SCST pass over the training images (each image once, a random view)."""
    # Eval mode: sampling and re-scoring must use the same distribution (no dropout)
    decoder.eval()
    num_images, num_views = train_features.shape[:2]
    rewards_seen, losses = [], []

    for step, start in enumerate(range(0, num_images, batch_size)):
        if max_steps is not None and step >= max_steps:
            break
        images = image_order[start:start + batch_size]
        view = torch.randint(num_views, (images.shape[0],), generator=generator).to(device)
        features = train_features[images, view].float()

        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            ids, log_probs, mask = sample_captions(decoder, features, vocab.start_id, vocab.end_id,
                                                   num_samples, vocab.banned_ids)
        captions = [vocab.decode(row) for row in ids.tolist()]
        image_index = images.repeat_interleave(num_samples).tolist()
        rewards = torch.tensor(cider.score_batch(captions, image_index), device=device, dtype=torch.float)

        loss = scst_loss(log_probs.float(), mask, rewards, num_samples)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(decoder.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        rewards_seen.append(rewards.mean().item())
        losses.append(loss.item())

    return {"scst_loss": float(np.mean(losses)), "sample_cider": float(np.mean(rewards_seen))}
