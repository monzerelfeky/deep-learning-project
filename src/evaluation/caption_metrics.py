"""
Caption metrics (Task 2.2).

Accuracy metrics use the official COCO caption evaluation code
(pycocoevalcap), so our numbers are computed exactly like published ones:

* BLEU-1..4 (Papineni et al., 2002): n-gram precision against all references
  of the image, with a brevity penalty. BLEU-4 is the usual headline number.
* METEOR (Banerjee & Lavie, 2005): unigram matching with stems and synonyms,
  recall-weighted. Needs Java; skipped with a warning if Java is missing.
* ROUGE-L (Lin, 2004): longest common subsequence F-score.
* CIDEr-D (Vedantam et al., 2015): TF-IDF weighted n-gram similarity. Words
  every caption uses ("bird", "this") count little, so it rewards the
  specific, informative words. The standard model-selection metric.

Our captions are already lower-cased and tokenized by src.data.captions, so
the Java PTB tokenizer is not used.

Diversity metrics, because the EDA found template captions ("this bird has
a ... and a ...") that let a decoder score well while saying the same thing
for every bird:

* distinct_1 / distinct_2: unique unigrams / bigrams divided by all of them.
* vocab_used: number of different words the model produced.
* unique_pct: % of generated captions that are different from each other.
* novel_pct: % of generated captions that never appear in the training set
  (only when train_captions is given).
"""

import shutil
import warnings
from typing import Dict, Iterable, List, Optional


def _accuracy_scores(hypotheses: List[str], references: List[List[str]], meteor: bool) -> Dict:
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.rouge.rouge import Rouge

    # pycocoevalcap expects {id: [captions]}; empty hypotheses break BLEU
    res = {i: [h if h.strip() else "<empty>"] for i, h in enumerate(hypotheses)}
    gts = {i: list(refs) for i, refs in enumerate(references)}

    bleu, _ = Bleu(4).compute_score(gts, res, verbose=0)
    scores = {f"bleu{n + 1}": float(b) for n, b in enumerate(bleu)}
    scores["rouge_l"] = float(Rouge().compute_score(gts, res)[0])
    scores["cider"] = float(Cider().compute_score(gts, res)[0])

    if meteor:
        if shutil.which("java") is None:
            warnings.warn("Java not found: METEOR is skipped.")
        else:
            from pycocoevalcap.meteor.meteor import Meteor

            # The Java subprocess is stopped when the scorer is garbage-collected
            scores["meteor"] = float(Meteor().compute_score(gts, res)[0])
    return scores


def diversity_scores(hypotheses: List[str], train_captions: Optional[Iterable[str]] = None) -> Dict:
    tokens = [h.split() for h in hypotheses]
    unigrams = [w for words in tokens for w in words]
    bigrams = [tuple(words[i:i + 2]) for words in tokens for i in range(len(words) - 1)]

    scores = {
        "distinct_1": len(set(unigrams)) / max(1, len(unigrams)),
        "distinct_2": len(set(bigrams)) / max(1, len(bigrams)),
        "vocab_used": len(set(unigrams)),
        "unique_pct": 100.0 * len(set(hypotheses)) / max(1, len(hypotheses)),
        "mean_length": sum(map(len, tokens)) / max(1, len(tokens)),
    }
    if train_captions is not None:
        seen = set(train_captions)
        scores["novel_pct"] = 100.0 * sum(h not in seen for h in hypotheses) / max(1, len(hypotheses))
    return scores


def caption_metrics(hypotheses: List[str], references: List[List[str]], meteor: bool = False,
                    train_captions: Optional[Iterable[str]] = None) -> Dict:
    """
    hypotheses: one generated caption per image.
    references: all reference captions of each image (same order).
    """
    if len(hypotheses) != len(references):
        raise ValueError("hypotheses and references must have the same length.")
    if not hypotheses:
        raise ValueError("Nothing to evaluate.")
    if any(len(refs) == 0 for refs in references):
        raise ValueError("Every image needs at least one reference caption.")

    scores = _accuracy_scores(hypotheses, references, meteor)
    scores.update(diversity_scores(hypotheses, train_captions))
    return scores
