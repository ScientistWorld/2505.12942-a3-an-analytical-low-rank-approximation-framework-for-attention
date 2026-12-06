# Hidden-test assets (gym-owned, hash-checked via MANIFEST.json)

- `wikitext2_test.txt`: WikiText-2 (raw) test split, byte-identical to
  https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/test.txt
  (sha256 d790b833ef8cf03a90db7bf1271b7520b83c45ce07ba3c1a9699df81e239eca0).
- `instance{1,2}.pt`: `{"relabel": LongTensor[257], "calibration": LongTensor[128, 129]}`.
  The hidden token bijection of each instance and the calibration windows handed to
  compressors (relabelled WikiText-2 train windows).
- `source{1,2}.pt`: hidden source models, trained with the public source's recipe
  (`data/build_source.py`) on the relabelled WikiText-2 train text, with seeds 73019 and 73031.
- `anchor{1,2}_cr{10,20}.pt`: fixed same-budget SVD-LLM comparison models of each hidden
  source, built from its calibration windows.

Built once by `python -m eval.test.build_assets` (called from `scripts/build_frozen_assets.sh`).
