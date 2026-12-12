# Benchmarking Multilabel Topic Classification in the Kyrgyz Language

NB! The version of the dataset presented at the conference is tagged accordingly: [aist-2023-version](https://github.com/alexeyev/kyrgyz-multi-label-topic-classification/releases/tag/aist-2023-version).

Changes since then (latest first):
* [...](...): Triage; each of the 1,456 texts was scored by XLM-R-large in 5-fold multilabel-stratified out-of-fold prediction (4 epochs, max length 256, batch 8, lr 2e-5, fp16), so every text was predicted by a model that had not seen it during training. The OOF predictions and probs were then compared with the gold labels and rows were ranked by a bounded heuristic score `3 x max(0, 0.2 − p_min_assigned) + 2 x max(0, p_max_unassigned − 0.8)`, a weighted sum of how far the weakest assigned label falls below 0.2 and how far the strongest unassigned label rises above 0.8, yielding the 464-row review queue for manual inspection
* [Dec 12, 2026](https://github.com/alexeyev/kyrgyz-multi-label-topic-classification/pull/3): Dropping empty rows, boilerplate duplicate announcements, stray whitespace and injected Тектеш related-news blocks; replacing the inconsistent pre-tokenized column with a documented, deterministic tokenizer, leaving 1,450 articles (964 train / 486 test) with unchanged text, labels and IDs

Multi-label [24.kg](https://24.kg/kyrgyzcha/) Kyrgyz news articles classification into 20 topics: data &amp; baselines.

## Conference paper

The dataset has been introduced at the [AIST 2023](https://aistconf.org/) conference. [ArXiv preprint](https://arxiv.org/abs/2308.15952) is available.

```bibtex
@inproceedings{alekseev2023benchmarking,
  title={{Benchmarking Multilabel Topic Classification in the Kyrgyz Language}},
  author={Alekseev, Anton and Nikolenko, Sergey I. and Kabaeva, Gulnara Dzh.},
  booktitle={The 11th International Conference on Analysis of Images, Social Networks and Texts (AIST-2023)},
  pages={21--35},
  year={2023},
  organization={Springer}
}
```

