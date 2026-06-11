# Scientist Constraints

## Model

Scientists must use the compact decoder-only Transformer defined in `data/tiny_transformer.py` for this benchmark. The source model architecture, byte vocabulary, sequence length, and WikiText-2 training setup must remain comparable to the provided checkpoints. The goal is to improve post-training compression methodology, not to win by switching to a larger architecture or a pretrained external model.

## Data

Scientists must use only the WikiText-2 raw train/valid/test files downloaded by `scripts/download.sh`. The validation and test splits must not be used for training or calibration. No external language-modeling corpus may be added for this benchmark.

## Compression Budget

Compressed submissions must report `compression_ratio_percent` and `param_count_M`. A method should be compared at the same nominal internal-dimension reduction as the provided A3 reproduction unless it is explicitly exploring a different budget as an additional result. For the primary WikiText-2 pretraining experiment, A3 and SVD-LLM must stay within one percentage point of each other in reported compression ratio.

## Evaluation

Scores must be produced by `scripts/evaluate.sh` and written to `scoring/scores.json`. Evaluation code must not import from `method/`.

## Compliance Checklist

- [ ] Uses the shared compact Transformer family from `data/tiny_transformer.py`
- [ ] Uses only the provided WikiText-2 train split for training and calibration
- [ ] Does not train on validation or test text
- [ ] Reports perplexity, parameter count, and compression ratio
- [ ] Scores are produced by `scripts/evaluate.sh`
