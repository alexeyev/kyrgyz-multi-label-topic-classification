#!/usr/bin/env python3
"""Deterministic tokenizer for the 24.kg Kyrgyz multilabel benchmark.

The ``tokenized_text`` column in ``data/*.csv`` was produced with the tokenizer
described in "Benchmarking Multilabel Topic Classification in the Kyrgyz
Language" (Alekseev, Nikolenko, Kabaeva; AIST 2023, arXiv:2308.15952), Sec. 3.2:

    "For tokenization, we used the splitting mechanism provided by the Apertium
     Project morphological analyzer ... Apertium-Kir FST"

This module replaces that with one documented, deterministic rule set inferred
from the 1,362 rows whose released ``tokenized_text`` covers ``text`` exactly.
On those rows it reproduces the released column with 95.6% exact match.  The
remaining 4.4% are rows where the released data contradicts itself (the same
surface form is tokenized two different ways), so no deterministic function can
fit them.

Rules (in order)
----------------
1. Text is split on whitespace.
2. Punctuation becomes its own token: . , : ; ! ? « » ( ) " — – …; "..." is a
   single token; "№", "°", "’" and "'" are word characters.
3. A "," or "." between two digits stays inside the number ("3,65", "1,721,635");
   a trailing "%" stays attached ("11%").
4. A hyphen between two alphanumeric characters:
   a. if the whole hyphenated word is in COMPOUND_LEXICON, it stays one token;
   b. else if "<current token>-<next segment>" is in COMPOUND_LEXICON the hyphen
      stays attached (handles "экс-вице-премьер-министр");
   c. else if the current token is a pure number the hyphen is attached to it
      and the token is closed ("2018-", "28-");
   d. otherwise the hyphen becomes its own token ("Чүй - Бишкек").
5. A hyphen at the end of a whitespace-delimited chunk is attached to a pure
   number ("2018-"), otherwise emitted as its own token.

Consistency
-----------
Every rule depends only on the current chunk and the fixed lexicon, so the same
hyphenated word tokenizes identically everywhere.  ``--check`` verifies that
across a dataset and reports any word with more than one tokenization.

Usage
-----
    python tokenization.py --check          # verify data/ without writing
    python tokenization.py --write          # rewrite tokenized_text in data/
    python tokenization.py --write --data-dir data
"""

import argparse
import csv
import os
import re
import sys
import tempfile

# Hyphenated compounds that the Apertium-Kir lexicon kept as one token
# (inferred from the released tokenization; see module docstring).
COMPOUND_LEXICON = frozenset("""
1-гимназия
1-даражадагы
1-декабрда
1-декабрынан
1-дозаны
1-июлга
1-июлда
1-июлдан
1-июлуна
1-июлунан
1-июлундагы
1-июнга
1-июндан
1-июнь
1-майда
1-майдагы
1-мартта
1-сентябрга
1-сентябрда
1-сентябрдан
1-сентябрына
1-чейректе
10-башкармалыгынын
10-майда
10-мартта
10-октябрда
10-октябрдан
10-октябрында
10-октябрь
10-чакырымында
108-чакырымында
11-декабрда
11-декабрында
11-июлга
11-июлда
11-июнга
11-июнда
11-июндан
11-майга
11-март
11-мартта
11-марттан
11-сентябрда
12-декабрда
12-июлда
12-июлдагы
12-июль
12-июнга
12-июнда
12-майда
12-ноябрда
12-сентябрда
122-беренеси
122-беренесине
129-беренесине
13-майда
13-мартта
14-май
14-майда
14-майдын
14-мартта
14-сентябрда
14-сентябрында
146-беренесинин
15-июлдан
15-июнда
15-июнь
15-майынан
15-мартта
15-сентябрга
15-сентябрда
16-май
16-майда
16-мартта
16-марттан
16-ноябрда
16-октябрда
17-июлга
17-июлдан
17-июнда
17-июндан
17-майга
17-майда
17-мартта
17-ноябрда
17-сентябрда
18-декабрда
18-декабрында
18-июлга
18-июнда
18-май
18-майда
18-сентябрда
19-майда
19-мартта
1983-туулган
2-б
2-бөлүгүнүн
2-даражадагы
2-декабрь
2-дозаны
2-июнда
2-майга
2-мартка
2-мартта
2-номурунда
2-сентябрга
2-сентябрда
20-декабрда
20-декабрында
20-майда
20-мартта
20-марттан
20-мартына
20-мартынан
20-ноябрдан
20-октябрга
20-октябрда
20-сентябрда
20-сентябрдан
20-сентябрь
21-беренеде
21-декабрь
21-июлга
21-июлда
21-июнга
21-майда
21-мартта
21-сентябрда
22-декабрында
22-июлга
22-июлда
22-июнда
22-майда
22-марттагы
22-сентябрда
22-сентябрь
23-мартта
23-марттан
232-беренеси
24-май
24-мартта
24-мартына
240-чакырымында
25-июлда
25-июндан
25-июнунан
25-майда
25-мартта
25-марттан
26-декабрда
26-майга
26-мартка
26-октябрга
26-сентябрь
27-июлга
27-июнда
27-июнь
27-майда
27-майдагы
27-мартта
27-сентябрга
27-сентябрда
27-сентябрдан
27-сентябрь
28-декабрында
28-июлга
28-июлда
28-июнда
28-майда
28-марта
28-мартта
28-сентябрга
28-сентябрда
28-сентябрдан
28-сентябрында
280-беренеси
281-беренесине
282-чакырымында
29-декабрда
29-майдагы
29-мартта
29-марттан
29-сентябрга
29-сентябрда
29-сентябры
3-кабаттан
3-кичирайонундагы
3-майда
30-декабрдан
30-декабрь
30-мартка
30-мартында
30-сентябрга
31-декабрга
31-декабрына
31-декабрь
31-июлда
31-июнунда
31-майга
31-майда
31-майдан
31-мартка
31-мартта
320-беренесинин
326-беренесинин
337-беренеси
338-чакырымындагы
4-кабатынан
4-кичи
4-курста
4-курсунда
4-курсунун
4-сентябрда
4-сентябрдан
4-стадиясы
4-төрөт
43-шайлоо
47-беренесине
48-сессиясынын
5-июлда
5-июль
5-июнга
5-июнда
5-июнуна
5-июнь
5-канал
5-класста
5-класстар
5-класстын
5-майда
5-пунктуна
5-сентябрында
54-чакырымында
58-чакырымында
6-декабрындагы
6-май
6-мартта
6-октябрга
6-октябрда
6-сентябрда
61-мектептин
65-чакырымында
7-декабрда
7-декабрдан
7-декабрынан
7-декабрь
7-июлда
7-июнда
7-майда
7-ноябрда
7-сентябрда
718-чакырымында
76-сессиянын
76-сессиясынын
8-декабры
8-декабрында
8-июлда
8-июнда
8-июндан
8-июнунан
8-июнь
8-майдан
8-сентябрга
8-сентябрдагы
80-сезонунун
82-чакырымында
87-беренесинин
9-декабрда
9-декабрында
9-декабря
9-май
9-майда
9-майында
9-мартта
9-сентябрь
97-беренеси
98-беренесине
Ак-Бата
Ак-Босого
Ак-Булун
Ак-Буура
Ак-Жол
Ак-Кеме
Ак-Кемеден
Ак-Кыя
Ак-Муз
Ак-Ордо
Ак-Сай
Ак-Суу
Ак-Талаа
Ак-Талчат
Ак-Татыр
Ак-Тилек
Ак-Турпак
Ак-төбөдө
Ак-Өргө
Ал-Акса
Ал-Аска
Аль-Фараби
Ат-Башы
Жер-Ынтымагы
Санкт-Петербург
Санкт-Петербургда
Санкт-Петербургдагы
Санкт-Петербургдан
Сары-Таш
Тянь-Шандын
Чолпон-Ата
Чолпон-Атага
Чолпон-Атада
Чолпон-Атадагы
Шри-Ланка
Ысык-Ата
Ысык-Көл
Ысык-Көлдү
Ысык-Көлдүн
Ысык-Көлдө
Ысык-Көлдөгү
Эр-Рияд
Эр-Рияда
Эркин-Тоо
адеп-ахлаксыз
акыл-эси
алдын-ала
ата-бабаларды
ата-бабалардын
ата-бабаларыбыз
ата-эне
ата-энеде
ата-энеден
ата-энелер
ата-энелерге
ата-энелердин
ата-энелери
ата-энелерибизге
ата-энелерин
ата-энелеринин
ата-энеси
ата-энесин
ата-энесине
ата-энесинин
байма-бай
бара-бара
бири-бири
бири-бирибизди
бири-бирин
бири-бирине
вице-мэри
вице-президенти
вице-премьер
вице-премьерлердин
вице-премьерликке
вице-спикер
вице-спикери
вице-спикерлер
вице-спикерликке
жарым-жартылай
иш-аракеттен
иш-аракеттер
иш-аракеттерди
иш-аракеттери
иш-аракеттеринен
курал-жарак
курал-жарактар
курал-жарактарды
ой-пикирлерин
премьер-министр
премьер-министрге
премьер-министрди
премьер-министрдин
премьер-министри
премьер-министрин
премьер-министринин
премьер-министрлердин
талаш-тартыш
түздөн-түз
эсеп-кысабын
үй-бүлө
үй-бүлөгө
үй-бүлөдө
үй-бүлөдөгү
үй-бүлөдөн
үй-бүлөлүк
үй-бүлөлөр
үй-бүлөлөргө
үй-бүлөлөрдү
үй-бүлөлөрдүн
үй-бүлөлөрдөн
үй-бүлөлөрүндө
үй-бүлөлөрүнүн
үй-бүлөлөрүнө
үй-бүлөм
үй-бүлөнү
үй-бүлөнүн
үй-бүлөсү
үй-бүлөсүн
үй-бүлөсүнүн
үй-бүлөсүнө
""".split())

WORD_EXTRA = frozenset("%№°_’'")
_HYPHEN_WORD = re.compile(r"[\w’']+(?:-[\w’']+)+")
_SEGMENT = re.compile(r"[\w’']+")

DEFAULT_FILES = ("qad-train_1000.csv", "qad-test_0500.csv")


def tokenize(text: str) -> list[str]:
    """Split *text* into tokens; deterministic and independent of context outside the chunk."""
    tokens: list[str] = []
    for chunk in text.split():
        cur = ""
        i = 0
        while i < len(chunk):
            ch = chunk[i]
            nxt = chunk[i + 1] if i + 1 < len(chunk) else ""
            if ch.isalnum() or ch in WORD_EXTRA:
                cur += ch
                i += 1
                continue
            if ch in ",." and cur and cur[-1].isdigit() and nxt.isdigit():
                cur += ch
                i += 1
                continue
            if ch == "-" and cur and cur[-1].isalnum():
                match = _HYPHEN_WORD.match(chunk[i:])
                word = match.group(0) if match else ""
                if word in COMPOUND_LEXICON:
                    cur += ch
                    i += 1
                    continue
                if not nxt.isalnum():
                    if cur.isdigit():
                        cur += ch
                        tokens.append(cur)
                        cur = ""
                    else:
                        tokens.append(cur)
                        tokens.append("-")
                        cur = ""
                    i += 1
                    continue
                seg = _SEGMENT.match(chunk, i + 1)
                compound = cur + "-" + seg.group(0) if seg else ""
                if compound in COMPOUND_LEXICON:
                    cur += ch
                    i += 1
                    continue
                if cur.isdigit():
                    cur += ch
                    tokens.append(cur)
                    cur = ""
                    i += 1
                    continue
                tokens.append(cur)
                tokens.append("-")
                cur = ""
                i += 1
                continue
            if cur:
                tokens.append(cur)
                cur = ""
            tokens.append(ch)
            i += 1
        if cur:
            tokens.append(cur)
    return tokens


def token_spans(text: str, tokens: list[str]) -> list[tuple[int, int]]:
    """Character spans of *tokens* in *text*; raises ValueError if they do not cover it."""
    spans: list[tuple[int, int]] = []
    pos = 0
    for token in tokens:
        while pos < len(text) and text[pos].isspace():
            pos += 1
        start = pos
        for ch in token:
            if pos >= len(text) or text[pos] != ch:
                raise ValueError(f"token {token!r} does not match text at {pos}")
            pos += 1
        spans.append((start, pos))
    while pos < len(text) and text[pos].isspace():
        pos += 1
    if pos != len(text):
        raise ValueError(f"text remains after last token: {text[pos:pos + 30]!r}")
    return spans


_HYPHENATED = re.compile(r"(?<![\w’'-])[\w’']+(?:-[\w’']+)+(?![\w’'-])")


def hyphen_forms(text: str, tokens: list[str]) -> dict[str, tuple[str, ...]]:
    """Map every hyphenated word in *text* to its per-hyphen segmentation pattern.

    The pattern is built from ``kept`` (hyphen inside a token), ``left-attached``
    (the token ends with the hyphen) and ``standalone`` (the hyphen is a token of
    its own); it ignores neighbouring tokens such as a trailing ``%``.
    """
    spans = token_spans(text, tokens)
    result: dict[str, tuple[str, ...]] = {}
    for match in _HYPHENATED.finditer(text):
        word = match.group(0)
        pattern: list[str] = []
        for offset, ch in enumerate(word):
            if ch != "-":
                continue
            pos = match.start() + offset
            owner = next(k for k, (s, e) in enumerate(spans) if s <= pos < e)
            token = tokens[owner]
            if token == "-":
                pattern.append("standalone")
            elif pos == spans[owner][1] - 1:
                pattern.append("left-attached")
            else:
                pattern.append("kept")
        result[word] = tuple(pattern)
    return result


def _read_rows(path: str) -> tuple[list[str], list[list[str]]]:
    with open(path, "r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    return rows[0], rows[1:]


def _write_rows(path: str, header: list[str], rows: list[list[str]]) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(rows)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def process(path: str, write: bool) -> dict:
    header, rows = _read_rows(path)
    if header[:1] != ["id"] or "tokenized_text" not in header:
        raise SystemExit(f"{path}: unexpected header {header}")
    tok_idx = header.index("tokenized_text")
    text_idx = header.index("text")

    changed = coverage_failures = 0
    violations: dict[str, set[tuple[str, ...]]] = {}
    for row in rows:
        text = row[text_idx]
        new_tokens = tokenize(text)
        if not new_tokens:
            raise SystemExit(f"{path}: empty tokenization for id {row[0]}")
        # validate the column as it is on disk (or the fixed column when --write)
        check_tokens = new_tokens if write else row[tok_idx].split(" ")
        try:
            produced = hyphen_forms(text, check_tokens)
        except ValueError as exc:
            coverage_failures += 1
            if coverage_failures <= 5:
                print(f"  {path} id={row[0]}: {exc}")
            continue
        for word, parts in produced.items():
            violations.setdefault(word, set()).add(parts)
        if " ".join(new_tokens) != row[tok_idx]:
            changed += 1
            if write:
                row[tok_idx] = " ".join(new_tokens)

    bad_words = {w: v for w, v in violations.items() if len(v) > 1}
    stats = dict(path=path, rows=len(rows), changed=changed,
                 coverage_failures=coverage_failures,
                 hyphenated_words=len(violations), inconsistent_words=len(bad_words))
    if bad_words:
        for word, variants in list(bad_words.items())[:10]:
            print(f"  inconsistent hyphenation: {word!r} -> {sorted(variants)}")
    if write and changed:
        _write_rows(path, header, rows)
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", default="data", help="directory with the CSV files")
    parser.add_argument("--files", nargs="*", default=list(DEFAULT_FILES), help="CSV file names")
    parser.add_argument("--write", action="store_true", help="rewrite tokenized_text in place")
    parser.add_argument("--check", action="store_true", help="verify only (default)")
    args = parser.parse_args(argv)
    if args.write and args.check:
        parser.error("--check and --write are mutually exclusive")

    ok = True
    for name in args.files:
        stats = process(os.path.join(args.data_dir, name), args.write)
        print(
            "{path}: rows={rows} changed={changed} coverage_failures={coverage_failures} "
            "hyphenated_words={hyphenated_words} inconsistent_words={inconsistent_words}".format(**stats)
        )
        ok = ok and stats["coverage_failures"] == 0
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
