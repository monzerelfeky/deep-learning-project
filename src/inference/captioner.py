"""
Caption any image with a trained caption checkpoint (Task 2.2 inference).

    from src.inference.captioner import Captioner
    captioner = Captioner.from_checkpoint("checkpoints/captioning/<run>/best_model.pt")
    captioner.caption("bird.jpg")                       # -> "this bird has a red crown and ..."

    python -m src.inference.captioner --checkpoint <best_model.pt> --image bird.jpg [--beam-size 3]

The checkpoint holds the frozen encoder, the decoder, the vocabulary and the
decoding strategy chosen on validation, so this file is all that is needed.
"""

import argparse
from pathlib import Path
from typing import List, Optional, Union

import torch
from PIL import Image

from src.data.caption_data import Vocabulary, encoder_from_spec, grid_features
from src.data.transforms import get_transforms
from src.models.captioning import beam_search, build_decoder, greedy_decode


class Captioner:
    def __init__(self, encoder, decoder, vocab: Vocabulary, transform, decoding: dict, device):
        self.encoder = encoder.eval().to(device)
        self.decoder = decoder.eval().to(device)
        self.vocab = vocab
        self.transform = transform
        self.decoding = decoding
        self.device = device

    @classmethod
    def from_checkpoint(cls, checkpoint_path, device: Optional[str] = None) -> "Captioner":
        device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if checkpoint.get("task") != "captioning":
            raise ValueError(f"{checkpoint_path} is not a caption checkpoint.")

        encoder, model_type = encoder_from_spec(checkpoint["encoder_spec"])
        vocab = Vocabulary(checkpoint["vocab"])
        decoder = build_decoder(checkpoint["decoder_config"], len(vocab), checkpoint["max_words"] + 2,
                                checkpoint["feature_dim"], checkpoint["num_regions"])
        decoder.load_state_dict(checkpoint["decoder_state_dict"])
        transform = get_transforms(model_type, checkpoint["image_size"], is_training=False)
        return cls(encoder, decoder, vocab, transform, checkpoint["decoding"], device)

    def _features(self, images: List[Image.Image]) -> torch.Tensor:
        batch = torch.stack([self.transform(image.convert("RGB")) for image in images]).to(self.device)
        with torch.no_grad():
            return grid_features(self.encoder, batch).float()

    def caption_batch(self, images: List[Union[str, Path, Image.Image]], beam_size: Optional[int] = None,
                      no_repeat_ngram: Optional[int] = None) -> List[str]:
        images = [Image.open(i) if isinstance(i, (str, Path)) else i for i in images]
        features = self._features(images)
        strategy = dict(self.decoding)
        if beam_size is not None:
            strategy["beam_size"] = beam_size
        if no_repeat_ngram is not None:
            strategy["no_repeat_ngram"] = no_repeat_ngram

        if strategy.get("beam_size", 1) > 1:
            ids = beam_search(self.decoder, features, self.vocab.start_id, self.vocab.end_id,
                              beam_size=strategy["beam_size"],
                              length_penalty=strategy.get("length_penalty", 0.7),
                              no_repeat_ngram=strategy.get("no_repeat_ngram", 0),
                              banned_ids=self.vocab.banned_ids)
        else:
            ids = greedy_decode(self.decoder, features, self.vocab.start_id, self.vocab.end_id,
                                banned_ids=self.vocab.banned_ids)
        return [self.vocab.decode(row) for row in ids.tolist()]

    def caption(self, image: Union[str, Path, Image.Image], **kwargs) -> str:
        return self.caption_batch([image], **kwargs)[0]

    def caption_with_attention(self, image: Union[str, Path, Image.Image]):
        """
        Greedy caption plus the attention map of every word, [words, 7, 7]
        (attention decoders only, i.e. the LSTM). Returns (words, maps).
        """
        image = Image.open(image) if isinstance(image, (str, Path)) else image
        features = self._features([image])
        ids, attention = greedy_decode(self.decoder, features, self.vocab.start_id,
                                       self.vocab.end_id, return_attention=True,
                                       banned_ids=self.vocab.banned_ids)
        if attention is None:
            raise ValueError("This decoder has no per-word attention (use the LSTM decoder).")
        words = self.vocab.decode(ids[0].tolist()).split()
        side = int(features.shape[1] ** 0.5)
        maps = attention[0, : len(words)].reshape(len(words), side, side).cpu()
        return words, maps


def predict(checkpoint_path, image_path, output_path=None, **kwargs) -> str:
    """Task API used by the CLI: image file -> caption string."""
    caption = Captioner.from_checkpoint(checkpoint_path).caption(image_path, **kwargs)
    if output_path:
        Path(output_path).write_text(caption + "\n", encoding="utf-8")
    return caption


def main(argv=None):
    parser = argparse.ArgumentParser(description="Caption an image with a trained checkpoint.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True, nargs="+")
    parser.add_argument("--beam-size", type=int, default=None, help="override the saved strategy")
    parser.add_argument("--device", default=None, help="cuda or cpu (default: cuda when available)")
    args = parser.parse_args(argv)

    captioner = Captioner.from_checkpoint(args.checkpoint, args.device)
    for path, caption in zip(args.image, captioner.caption_batch(args.image, beam_size=args.beam_size)):
        print(f"{path}: {caption}")


if __name__ == "__main__":
    main()
