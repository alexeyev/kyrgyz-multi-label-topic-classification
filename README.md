# Benchmarking Multilabel Topic Classification in the Kyrgyz Language

NB! The version of the dataset presented at the conference is tagged accordingly: [aist-2023-version](https://github.com/alexeyev/kyrgyz-multi-label-topic-classification/releases/tag/aist-2023-version).

Changes since then:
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

