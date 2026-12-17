"""
Caption decoders for Task 2.2: frozen visual encoder -> autoregressive decoder.

Both decoders read the encoder's grid features [B, R, C] (R = 49 regions of
a 7x7 map, C = 512) and share one interface, so training, greedy decoding
and beam search work with either of them:

    memory = decoder.encode(features)                  # project the regions once
    logits, extras = decoder(memory, tokens_in)        # teacher forcing (training)
    state = decoder.init_state(memory)                 # incremental decoding
    logits, state, attention = decoder.step(memory, state, last_tokens)

* AttentionLSTMDecoder: "Show, Attend and Tell" (Xu et al., 2015). An LSTM
  that attends over the 49 regions at every word (soft attention with a
  sigmoid gate) and adds the doubly stochastic attention penalty. Baseline,
  and it gives per-word attention maps for the report.
* TransformerCaptionDecoder: pre-LN Transformer decoder (Vaswani et al.,
  2017) with causal self-attention over the words and cross-attention to the
  regions. Learned 2D position embeddings for the regions, weight tying
  between the input embedding and the output layer (Press & Wolf, 2017).
"""

import math
from abc import ABC, abstractmethod

import torch
from torch import nn


class CaptionDecoder(nn.Module, ABC):
    """Shared interface of every caption decoder."""

    def __init__(self, vocab_size: int, max_len: int, pad_id: int = 0):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_len = max_len          # tokens per sequence, <start> and <end> included
        self.pad_id = pad_id

    @abstractmethod
    def encode(self, features: torch.Tensor):
        """[B, R, C] encoder features -> decoder memory."""

    @abstractmethod
    def forward(self, memory, tokens: torch.Tensor):
        """Teacher forcing: tokens [B, T] -> (logits [B, T, V], extras dict)."""

    @abstractmethod
    def init_state(self, memory):
        """Decoding state before the first word."""

    @abstractmethod
    def step(self, memory, state, tokens: torch.Tensor):
        """Last tokens [B] -> (logits [B, V], new state, attention [B, R] or None)."""


# ------------------------------------------------------------------- LSTM

class SoftAttention(nn.Module):
    """Additive (Bahdanau) attention over the image regions."""

    def __init__(self, feature_dim: int, hidden_dim: int, attention_dim: int):
        super().__init__()
        self.feature_proj = nn.Linear(feature_dim, attention_dim)
        self.hidden_proj = nn.Linear(hidden_dim, attention_dim)
        self.score = nn.Linear(attention_dim, 1)

    def forward(self, features, projected_features, hidden):
        scores = self.score(torch.tanh(projected_features + self.hidden_proj(hidden)[:, None]))
        alpha = scores.squeeze(-1).softmax(dim=1)                    # [B, R]
        context = (alpha[..., None] * features).sum(dim=1)           # [B, C]
        return context, alpha


class AttentionLSTMDecoder(CaptionDecoder):
    def __init__(self, vocab_size, max_len, feature_dim=512, embed_dim=512, hidden_dim=512,
                 attention_dim=512, dropout=0.5, pad_id=0, **_):
        super().__init__(vocab_size, max_len, pad_id)
        self.feature_norm = nn.LayerNorm(feature_dim)
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.attention = SoftAttention(feature_dim, hidden_dim, attention_dim)
        self.gate = nn.Linear(hidden_dim, feature_dim)               # how much context to use
        self.init_h = nn.Linear(feature_dim, hidden_dim)
        self.init_c = nn.Linear(feature_dim, hidden_dim)
        self.cell = nn.LSTMCell(embed_dim + feature_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_dim, vocab_size)

    def encode(self, features):
        features = self.feature_norm(features.float())
        return {"features": features, "projected": self.attention.feature_proj(features)}

    def init_state(self, memory):
        mean = memory["features"].mean(dim=1)
        return torch.tanh(self.init_h(mean)), torch.tanh(self.init_c(mean))

    def step(self, memory, state, tokens):
        h, c = state
        context, alpha = self.attention(memory["features"], memory["projected"], h)
        context = torch.sigmoid(self.gate(h)) * context
        h, c = self.cell(torch.cat([self.embedding(tokens), context], dim=1), (h, c))
        return self.output(self.dropout(h)), (h, c), alpha

    def forward(self, memory, tokens):
        state = self.init_state(memory)
        logits, alphas = [], []
        for t in range(tokens.shape[1]):
            step_logits, state, alpha = self.step(memory, state, tokens[:, t])
            logits.append(step_logits)
            alphas.append(alpha)
        return torch.stack(logits, dim=1), {"attention": torch.stack(alphas, dim=1)}


def doubly_stochastic_penalty(attention: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Show, Attend and Tell regulariser: over a caption, every region should
    receive about one unit of attention in total, so the model looks at the
    whole bird instead of one spot. attention [B, T, R], mask [B, T].
    """
    total = (attention * mask[..., None]).sum(dim=1)                 # [B, R]
    return ((1.0 - total) ** 2).mean()


# ------------------------------------------------------------ Transformer

class TransformerCaptionDecoder(CaptionDecoder):
    def __init__(self, vocab_size, max_len, feature_dim=512, d_model=512, num_layers=3,
                 num_heads=8, ff_dim=2048, dropout=0.3, num_regions=49, pad_id=0, **_):
        super().__init__(vocab_size, max_len, pad_id)
        self.d_model = d_model
        self.visual_proj = nn.Sequential(nn.LayerNorm(feature_dim), nn.Linear(feature_dim, d_model))
        self.region_pos = nn.Parameter(torch.zeros(1, num_regions, d_model))
        self.memory_norm = nn.LayerNorm(d_model)

        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.word_pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        self.dropout = nn.Dropout(dropout)

        layer = nn.TransformerDecoderLayer(
            d_model, num_heads, ff_dim, dropout, activation="gelu",
            batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers)
        self.final_norm = nn.LayerNorm(d_model)
        self.output = nn.Linear(d_model, vocab_size, bias=False)
        self.output.weight = self.embedding.weight                   # weight tying

        nn.init.normal_(self.embedding.weight, std=d_model ** -0.5)
        nn.init.normal_(self.region_pos, std=0.02)
        nn.init.normal_(self.word_pos, std=0.02)

    def encode(self, features):
        memory = self.visual_proj(features.float()) + self.region_pos[:, : features.shape[1]]
        return self.memory_norm(self.dropout(memory))

    def _decode(self, memory, tokens):
        length = tokens.shape[1]
        x = self.embedding(tokens) * math.sqrt(self.d_model) + self.word_pos[:, :length]
        # True = may NOT attend (same boolean convention as the padding mask)
        causal = torch.ones(length, length, dtype=torch.bool, device=tokens.device).triu(1)
        x = self.decoder(
            self.dropout(x), memory, tgt_mask=causal,
            tgt_key_padding_mask=tokens.eq(self.pad_id),
        )
        return self.output(self.final_norm(x))

    def forward(self, memory, tokens):
        return self._decode(memory, tokens), {}

    def init_state(self, memory):
        # The state is the prefix decoded so far (empty before <start>)
        return memory.new_zeros((memory.shape[0], 0), dtype=torch.long)

    def step(self, memory, state, tokens):
        prefix = torch.cat([state, tokens[:, None]], dim=1)
        return self._decode(memory, prefix)[:, -1], prefix, None


# ---------------------------------------------------------------- factory

DECODERS = {"lstm": AttentionLSTMDecoder, "transformer": TransformerCaptionDecoder}


def build_decoder(config: dict, vocab_size: int, max_len: int, feature_dim: int, num_regions: int):
    """
    config: the 'decoder' section of configs/captioning.yaml, e.g.
    {type: transformer, transformer: {d_model: 512, ...}, lstm: {hidden_dim: 512, ...}}.
    Only the sub-section named by 'type' is used.
    """
    kind = config["type"]
    if kind not in DECODERS:
        raise ValueError(f"Unknown decoder '{kind}'. Choose one of {sorted(DECODERS)}.")
    return DECODERS[kind](vocab_size=vocab_size, max_len=max_len, feature_dim=feature_dim,
                          num_regions=num_regions, **config.get(kind, {}))


# ------------------------------------------------------------- generation

def _index_state(state, index):
    """Select rows of a (possibly nested) decoding state."""
    if isinstance(state, torch.Tensor):
        return state.index_select(0, index)
    if isinstance(state, (tuple, list)):
        return type(state)(_index_state(s, index) for s in state)
    if isinstance(state, dict):
        return {k: _index_state(v, index) for k, v in state.items()}
    raise TypeError(f"Unsupported state type: {type(state)}")


def _ban(logits, banned_ids):
    """Tokens that must never be generated (<pad>, <start>, <unk>)."""
    if banned_ids:
        logits[:, list(banned_ids)] = float("-inf")
    return logits


@torch.no_grad()
def greedy_decode(decoder, features, start_id, end_id, max_len=None, return_attention=False,
                  banned_ids=None):
    """
    Pick the most likely word at every step. Returns token ids [B, <=max_len-1].
    banned_ids defaults to (<pad>, <start>); pass <unk> too to forbid it.
    """
    decoder.eval()
    banned_ids = (decoder.pad_id, start_id) if banned_ids is None else banned_ids
    max_len = max_len or decoder.max_len
    memory = decoder.encode(features)
    state = decoder.init_state(memory)
    tokens = torch.full((features.shape[0],), start_id, dtype=torch.long, device=features.device)
    finished = torch.zeros_like(tokens, dtype=torch.bool)
    outputs, attentions = [], []

    for _ in range(max_len - 1):
        logits, state, attention = decoder.step(memory, state, tokens)
        tokens = _ban(logits.float(), banned_ids).argmax(dim=-1).masked_fill(finished, end_id)
        outputs.append(tokens)
        if attention is not None:
            attentions.append(attention)
        finished |= tokens.eq(end_id)
        if finished.all():
            break

    ids = torch.stack(outputs, dim=1)
    if return_attention:
        return ids, (torch.stack(attentions, dim=1) if attentions else None)
    return ids


def _ngrams_blocked(sequence, n):
    """Words that would repeat an n-gram already present in sequence."""
    if n <= 0 or len(sequence) < n - 1:
        return set()
    prefix = tuple(sequence[len(sequence) - n + 1:]) if n > 1 else ()
    seen = set()
    for i in range(len(sequence) - n + 1):
        if tuple(sequence[i:i + n - 1]) == prefix:
            seen.add(sequence[i + n - 1])
    return seen


@torch.no_grad()
def beam_search(decoder, features, start_id, end_id, beam_size=3, max_len=None,
                length_penalty=0.7, no_repeat_ngram=0, banned_ids=None):
    """
    Batched beam search. Keeps the beam_size best partial captions per image
    and returns the best finished one, ranked by log-probability divided by
    length ** length_penalty (otherwise short captions always win).
    no_repeat_ngram > 0 forbids repeating any n-gram (e.g. 3 stops
    "with a white belly and a white belly").
    """
    decoder.eval()
    banned_ids = (decoder.pad_id, start_id) if banned_ids is None else banned_ids
    max_len = max_len or decoder.max_len
    batch, device = features.shape[0], features.device
    k = beam_size

    memory = decoder.encode(features)
    expand = torch.arange(batch, device=device).repeat_interleave(k)
    memory = _index_state(memory, expand)
    state = decoder.init_state(memory)

    tokens = torch.full((batch * k,), start_id, dtype=torch.long, device=device)
    scores = torch.zeros(batch, k, device=device)
    scores[:, 1:] = float("-inf")                                    # all beams start identical
    sequences = torch.empty((batch * k, 0), dtype=torch.long, device=device)
    finished = torch.zeros(batch * k, dtype=torch.bool, device=device)

    for step in range(max_len - 1):
        logits, state, _ = decoder.step(memory, state, tokens)
        log_probs = _ban(logits.float(), banned_ids).log_softmax(dim=-1)   # [B*k, V]

        # A finished beam can only continue with <end>, at no cost
        log_probs[finished] = float("-inf")
        log_probs[finished, end_id] = 0.0

        if no_repeat_ngram > 0 and step >= no_repeat_ngram - 1:
            rows = sequences.tolist()
            for row, sequence in enumerate(rows):
                if not finished[row]:
                    for word in _ngrams_blocked(sequence, no_repeat_ngram):
                        log_probs[row, word] = float("-inf")

        candidates = (scores.view(-1, 1) + log_probs).view(batch, -1)   # [B, k*V]
        scores, flat = candidates.topk(k, dim=1)
        beam = flat // log_probs.shape[1]
        word = flat % log_probs.shape[1]

        rows = (torch.arange(batch, device=device)[:, None] * k + beam).view(-1)
        state = _index_state(state, rows)
        sequences = torch.cat([sequences[rows], word.view(-1, 1)], dim=1)
        finished = finished[rows] | word.view(-1).eq(end_id)
        tokens = word.view(-1)
        if finished.all():
            break

    # Length-normalised ranking (length = words before <end>, plus <end>)
    is_end = sequences.eq(end_id)
    lengths = torch.where(is_end.any(dim=1), is_end.float().argmax(dim=1) + 1,
                          torch.full_like(finished, sequences.shape[1], dtype=torch.long))
    normalised = scores.view(-1) / lengths.float().clamp(min=1) ** length_penalty
    best = normalised.view(batch, k).argmax(dim=1)
    return sequences.view(batch, k, -1)[torch.arange(batch, device=device), best]
