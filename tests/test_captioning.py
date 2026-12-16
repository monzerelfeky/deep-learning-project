"""Offline unit tests for Task 2.2 (captioning): no dataset download, CPU only."""

import pytest
import torch

from src.data.caption_data import Vocabulary, build_training_pairs, encoder_from_spec, grid_features
from src.evaluation.caption_metrics import caption_metrics, diversity_scores
from src.models.captioning import (
    AttentionLSTMDecoder,
    TransformerCaptionDecoder,
    _ngrams_blocked,
    beam_search,
    build_decoder,
    doubly_stochastic_penalty,
    greedy_decode,
)

CAPTIONS = ["this bird has a red crown", "a small bird with white wings", "this bird is red"]
MAX_WORDS = 8


@pytest.fixture
def vocab():
    return Vocabulary.from_captions(CAPTIONS, min_freq=1)


def make_decoder(kind, vocab_size, max_len=MAX_WORDS + 2):
    torch.manual_seed(0)
    config = {"type": kind,
              "transformer": {"d_model": 32, "num_layers": 2, "num_heads": 4, "ff_dim": 64, "dropout": 0.0},
              "lstm": {"embed_dim": 16, "hidden_dim": 32, "attention_dim": 16, "dropout": 0.0}}
    return build_decoder(config, vocab_size, max_len, feature_dim=24, num_regions=9).eval()


# ------------------------------------------------------------- vocabulary

def test_vocab_roundtrip(vocab):
    ids = vocab.encode("this bird has a red crown", MAX_WORDS)
    assert len(ids) == MAX_WORDS + 2
    assert ids[0] == vocab.start_id and vocab.end_id in ids
    assert vocab.decode(ids[1:]) == "this bird has a red crown"


def test_unknown_words_and_save(vocab, tmp_path):
    assert vocab.encode("a purple bird", MAX_WORDS)[2] == vocab.unk_id
    vocab.save(tmp_path / "vocab.json")
    assert Vocabulary.load(tmp_path / "vocab.json").itos == vocab.itos


def test_vocab_requires_special_tokens():
    with pytest.raises(ValueError):
        Vocabulary(["bird", "red"])


def test_long_captions_are_dropped_not_truncated(vocab):
    captions = [["this bird is red", "this bird has a red crown and a small white wings"]]
    index, tokens, dropped = build_training_pairs(captions, vocab, max_words=5)
    assert dropped == 1 and tokens.shape == (1, 7) and index.tolist() == [0]


# ------------------------------------------------------------- decoders

@pytest.mark.parametrize("kind", ["transformer", "lstm"])
def test_decoder_forward_shapes(kind, vocab):
    decoder = make_decoder(kind, len(vocab))
    features = torch.randn(2, 9, 24)
    tokens = torch.tensor([vocab.encode(c, MAX_WORDS) for c in CAPTIONS[:2]])
    logits, extras = decoder(decoder.encode(features), tokens[:, :-1])
    assert logits.shape == (2, MAX_WORDS + 1, len(vocab))
    if kind == "lstm":
        assert extras["attention"].shape == (2, MAX_WORDS + 1, 9)
        torch.testing.assert_close(extras["attention"].sum(-1), torch.ones(2, MAX_WORDS + 1))


def test_transformer_is_causal(vocab):
    """Changing a later word must not change the predictions for earlier positions."""
    decoder = make_decoder("transformer", len(vocab))
    memory = decoder.encode(torch.randn(1, 9, 24))
    tokens = torch.tensor([vocab.encode("this bird has a red crown", MAX_WORDS)])
    changed = tokens.clone()
    changed[0, 5] = vocab.stoi["white"]
    a, _ = decoder(memory, tokens)
    b, _ = decoder(memory, changed)
    torch.testing.assert_close(a[0, :5], b[0, :5])
    assert not torch.allclose(a[0, 5:], b[0, 5:])


@pytest.mark.parametrize("kind", ["transformer", "lstm"])
def test_step_matches_teacher_forcing(kind, vocab):
    """Incremental decoding reproduces the full-sequence forward pass."""
    decoder = make_decoder(kind, len(vocab))
    memory = decoder.encode(torch.randn(1, 9, 24))
    tokens = torch.tensor([vocab.encode("this bird is red", MAX_WORDS)])[:, :5]
    full, _ = decoder(memory, tokens)
    state = decoder.init_state(memory)
    for t in range(tokens.shape[1]):
        logits, state, _ = decoder.step(memory, state, tokens[:, t])
        torch.testing.assert_close(logits, full[:, t], atol=1e-5, rtol=1e-4)


def test_tied_output_weights(vocab):
    decoder = make_decoder("transformer", len(vocab))
    assert decoder.output.weight is decoder.embedding.weight


def test_unknown_decoder_type(vocab):
    with pytest.raises(ValueError):
        build_decoder({"type": "gru"}, len(vocab), 10, 24, 9)


def test_doubly_stochastic_penalty_is_zero_for_uniform_coverage():
    attention = torch.full((1, 3, 3), 1 / 3)
    assert doubly_stochastic_penalty(attention, torch.ones(1, 3)).item() == pytest.approx(0.0)


# ------------------------------------------------------------- generation

@pytest.mark.parametrize("kind", ["transformer", "lstm"])
def test_beam_size_one_equals_greedy(kind, vocab):
    decoder = make_decoder(kind, len(vocab))
    features = torch.randn(3, 9, 24)
    greedy = greedy_decode(decoder, features, vocab.start_id, vocab.end_id)
    beam = beam_search(decoder, features, vocab.start_id, vocab.end_id, beam_size=1, length_penalty=0.0)
    decode = lambda ids: [vocab.decode(row) for row in ids.tolist()]  # noqa: E731
    assert decode(greedy) == decode(beam)


def test_beam_search_shapes_and_lengths(vocab):
    decoder = make_decoder("transformer", len(vocab))
    out = beam_search(decoder, torch.randn(4, 9, 24), vocab.start_id, vocab.end_id, beam_size=3)
    assert out.shape[0] == 4 and out.shape[1] <= MAX_WORDS + 1


def test_beam_search_respects_no_repeat_ngram(vocab):
    decoder = make_decoder("lstm", len(vocab))
    out = beam_search(decoder, torch.randn(4, 9, 24), vocab.start_id, vocab.end_id,
                      beam_size=3, no_repeat_ngram=2)
    for row in out.tolist():
        words = vocab.decode(row).split()
        bigrams = list(zip(words, words[1:]))
        assert len(bigrams) == len(set(bigrams))


def test_ngram_blocking():
    assert _ngrams_blocked([1, 2, 3, 1, 2], 3) == {3}
    assert _ngrams_blocked([1, 2], 3) == set()


# ------------------------------------------------------------- metrics

def test_perfect_caption_scores_high():
    refs = [["a small red bird with black wings", "this bird is red"],
            ["a white bird with a long neck", "a tall white bird"]]
    scores = caption_metrics([refs[0][0], refs[1][0]], refs)
    assert scores["bleu1"] == pytest.approx(1.0, abs=1e-6)
    assert scores["rouge_l"] > 0.8
    assert scores["cider"] > 0


def test_template_captions_are_flagged():
    hyps = ["this bird has a white belly"] * 4
    scores = diversity_scores(hyps, train_captions=["this bird has a white belly"])
    assert scores["unique_pct"] == 25.0
    assert scores["novel_pct"] == 0.0


def test_metrics_validate_input():
    with pytest.raises(ValueError):
        caption_metrics(["a bird"], [])
    with pytest.raises(ValueError):
        caption_metrics(["a bird"], [[]])


# ------------------------------------------------------------- encoders

def test_resnet18_spec_gives_frozen_encoder_and_49_regions():
    from src.models.classifier import BirdClassifier
    from src.models.transfer import ResNet18Encoder

    state = BirdClassifier(ResNet18Encoder(pretrained=False), num_classes=200).state_dict()
    encoder, model_type = encoder_from_spec({"architecture": None, "model_state_dict": state})
    assert model_type == "resnet18"
    assert not any(p.requires_grad for p in encoder.parameters())
    with torch.no_grad():
        assert grid_features(encoder, torch.randn(1, 3, 224, 224)).shape == (1, 49, 512)


def test_unsupported_encoder_spec():
    with pytest.raises(ValueError):
        encoder_from_spec({"architecture": None, "model_state_dict": {"x.weight": torch.zeros(1)}})


@pytest.mark.parametrize("kind", ["transformer", "lstm"])
def test_special_tokens_are_never_generated(kind, vocab):
    decoder = make_decoder(kind, len(vocab))
    features = torch.randn(8, 9, 24)
    for ids in (greedy_decode(decoder, features, vocab.start_id, vocab.end_id, banned_ids=vocab.banned_ids),
                beam_search(decoder, features, vocab.start_id, vocab.end_id, beam_size=3,
                            banned_ids=vocab.banned_ids)):
        assert not set(ids.flatten().tolist()) & set(vocab.banned_ids)


# ------------------------------------------------------------- SCST

def test_cider_d_matches_pycocoevalcap():
    """Same document frequencies -> exactly the official CIDEr-D."""
    from pycocoevalcap.cider.cider import Cider

    from src.training.scst import CiderD

    refs = [["a small red bird with black wings", "this bird is red with black wings", "a red bird"],
            ["a white bird with a long neck", "a tall white bird with long legs"],
            ["this bird has a yellow belly and grey wings", "a yellow bird with grey wings"]]
    hyps = ["a red bird with black wings", "a white bird with long legs", "this bird has a yellow belly"]
    official, per_image = Cider().compute_score({i: r for i, r in enumerate(refs)},
                                                {i: [h] for i, h in enumerate(hyps)})
    ours = CiderD(refs).score_batch(hyps, range(3))
    assert ours == pytest.approx(per_image, abs=1e-9)
    assert ours.mean() == pytest.approx(official, abs=1e-9)


def test_scst_advantage_is_zero_when_all_samples_score_the_same():
    from src.training.scst import scst_loss

    log_probs = torch.randn(6, 4, requires_grad=True)
    loss = scst_loss(log_probs, torch.ones(6, 4), torch.full((6,), 2.0), num_samples=3)
    loss.backward()
    assert loss.item() == pytest.approx(0.0)
    assert torch.count_nonzero(log_probs.grad) == 0


def test_scst_rewards_the_better_sample():
    from src.training.scst import scst_loss

    log_probs = torch.zeros(2, 3, requires_grad=True)
    scst_loss(log_probs, torch.ones(2, 3), torch.tensor([1.0, 0.0]), num_samples=2).backward()
    # Gradient descent raises the log-prob of the better sample, lowers the worse one
    assert (log_probs.grad[0] < 0).all() and (log_probs.grad[1] > 0).all()


@pytest.mark.parametrize("kind", ["transformer", "lstm"])
def test_sample_captions_shapes_and_mask(kind, vocab):
    from src.training.scst import sample_captions

    decoder = make_decoder(kind, len(vocab))
    ids, log_probs, mask = sample_captions(decoder, torch.randn(2, 9, 24), vocab.start_id,
                                           vocab.end_id, num_samples=4, banned_ids=vocab.banned_ids)
    assert ids.shape == log_probs.shape == mask.shape and ids.shape[0] == 8
    assert not set(ids.flatten().tolist()) & set(vocab.banned_ids)
    assert log_probs.requires_grad
    # The mask covers every token up to and including the first <end>
    for row_ids, row_mask in zip(ids.tolist(), mask.tolist()):
        length = row_ids.index(vocab.end_id) + 1 if vocab.end_id in row_ids else len(row_ids)
        assert row_mask[:length] == [1.0] * length and sum(row_mask) == length
