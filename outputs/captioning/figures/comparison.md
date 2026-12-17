| run | decoder | decoding | best_epoch | params | BLEU-1 | BLEU-4 | METEOR | ROUGE-L | CIDEr-D | unique % | novel % | words used | mean length |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| transformer_resnet18 | transformer | beam3 | scst 8 | 13529600 | 0.915 | 0.680 | 0.400 | 0.754 | 0.791 | 1.502 | 1.502 | 29 | 11.988 |
| lstm_resnet18 | lstm | beam3 | scst 14 | 5684391 | 0.917 | 0.680 | 0.402 | 0.755 | 0.750 | 1.760 | 1.329 | 36 | 11.997 |
| transformer_scratch_v3 | transformer | beam5 | scst 3 | 13529600 | 0.915 | 0.678 | 0.401 | 0.755 | 0.778 | 2.037 | 1.795 | 38 | 11.988 |
| lstm_scratch_v3 | lstm | beam5 | scst 14 | 5684391 | 0.916 | 0.666 | 0.394 | 0.749 | 0.729 | 1.778 | 2.572 | 34 | 11.988 |
