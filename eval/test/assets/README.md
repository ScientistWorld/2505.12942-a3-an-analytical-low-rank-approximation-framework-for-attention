# Hidden-test assets (gym-owned, hash-checked via MANIFEST.json)

- `wikitext2_test.txt`: WikiText-2 (raw) test split, byte-identical to
  https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/test.txt
  (sha256 d790b833ef8cf03a90db7bf1271b7520b83c45ce07ba3c1a9699df81e239eca0).
- `source.pt`: copy of `data/source/source.pt`, the frozen source model.
- `anchor_svd_llm_cr10.pt`, `anchor_svd_llm_cr20.pt`: copies of
  `data/source/svd_llm_cr{10,20}.pt`, the fixed same-budget SVD-LLM anchors.

Rebuilt (together with MANIFEST.json) only by `scripts/build_frozen_assets.sh`.
