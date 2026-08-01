# Fixture provenance

Everything under `fixtures/` is **derived text**. No third-party PDF is
committed to this repository.

The bundle exists so a fresh clone with no `NOESIS_PATH`, no API key and no
network runs the full test suite and the demo. Regenerate it with:

```bash
NOESIS_PATH=/path/to/noesis python scripts/build_fixtures.py
```

Total on disk: **2.7 MB** (`fixtures/manuscripts` 220 KB, `fixtures/corpora`
2.5 MB).

---

## 1. What is in it

Three ICLR 2024 submissions, chosen — not sampled — because each has a complete
set of atomized human review units *and* a resolved reference corpus small
enough to ship as text. They are from unrelated fields on purpose: a search
query that is on-topic for one is a genuine miss against the other two, so an
index spanning all three has to discriminate rather than return the only corpus
it holds.

| `draft_id` | Title | Decision | Sections | Chars | Review units | Reference docs | Chunks |
|---|---|---|---|---|---|---|---|
| `10eQ4Cfh8p` | Simultaneous Generation and Improvement: A Unified RL Paradigm for FJSP Optimization | Reject | 8 | 40,672 | 79 (59 weakness / 20 question) | 8 | 512 |
| `kKRbAY4CXv` | Neural Evolutionary Kernel Method: A Knowledge-Based Learning Architechture for Evolutionary PDEs | Reject | 12 | 59,400 | 72 (52 / 20) | 8 | 623 |
| `cXs5md5wAq` | Modelling Microbial Communities with Graph Neural Networks | Reject | 8 | 70,484 | 61 (46 / 15) | 8 | 746 |
| **Total** | | | **28** | **170,556** | **212 (157 / 55)** | **24** | **1,881** |

Four anonymous reviewers per manuscript, 12 reviewer records in total. All
three submissions were rejected, which is worth knowing before reading the
labels: these are 212 concerns from reviews that did not recommend acceptance.
Titles are reproduced from the OpenReview record, including the typo in
`kKRbAY4CXv` ("Architechture").

Layout:

```
fixtures/index.json                 bundle manifest and per-draft counts
fixtures/manuscripts/<id>.json      sections + review units + reference count
fixtures/corpora/<id>.json          reference-paper chunks, keyed by doc_id
```

---

## 2. Where each byte came from

All three sources are files in a Noesis checkout (`scripts/eval/`). Noesis
itself fetched them from OpenReview and from open-access publishers.

### 2.1 Manuscript sections — `fixtures/manuscripts/<id>.json` → `sections`

**Source.** `scripts/eval/openreview/ICLR.cc_2024_Conference/<id>.pdf`, the
author-posted submission PDF, downloaded by Noesis from the paper's public
OpenReview page.

**Why re-extracted rather than reused.** Noesis already stores parsed structure
in `scripts/eval/cache/exports/*.json`, but that cache carries section *titles
and word counts only* — the section text is stripped upstream by privacy code
before it reaches the cache. So reusing Noesis's GROBID/Docling output was never
an option, and `scripts/build_fixtures.py` extracts text itself with PyMuPDF
1.24.

**Transformation.** PDF → text lines with font size and layout-block position →
heading detection → text between headings, with runs of whitespace collapsed.

### 2.2 Human review units — `fixtures/manuscripts/<id>.json` → `review_units`

**Source.** `scripts/eval/cache/atomize/<sha256>.json`. These are the **labels**
the whole project is scored against: reviewer prose split into atomic,
independently-verifiable concerns.

**Licence.** ICLR 2024 reviews are posted publicly on OpenReview under the
venue's open-review policy and are readable without an account. Reviewers are
anonymous in the source and stay anonymous here — the bundle carries the
opaque handles `anon1`…`anon4` and no other reviewer identifier.

**Transformation, and its honest description.** The split from prose into units
was done *by Noesis, with GPT-5.2*, before this repo existed
(`scripts/eval/atomize_reviews.py`, prompt version `atomize_reviews_v1`). The
unit text is constrained to preserve reviewer wording, but the segmentation is
a model's judgment, not a human's. **These labels are human-authored in content
and machine-segmented in structure**, and any claim of "human-authored labels"
should carry that qualifier.

The atomize cache filenames are content hashes, so the paper→units mapping is
*recomputed* by `build_fixtures.py` from the OpenReview records using the same
key function. All 4 reviews for all 3 manuscripts resolved; across the full
Noesis eval set the same reconstruction resolves 61 of 61 cached files, which is
the check that the mapping is right rather than merely plausible.

### 2.3 Reference corpora — `fixtures/corpora/<id>.json`

**Source.** `scripts/eval/corpora/<id>/*.pdf` — the papers each manuscript
cites, resolved and downloaded by Noesis's BibTeX resolution pipeline from
open-access locations (arXiv, PMC, publisher OA landing pages).

**Licence.** Open access. The individual licences vary (arXiv perpetual
non-exclusive, CC-BY for the PMC items, publisher OA terms for the rest), which
is one reason no PDF is committed: the bundle carries only chunked text used
for retrieval, and `doc_id` preserves the author-year-title stem so any chunk
can be traced back to its paper.

**Transformation.** PDF → full text (PyMuPDF) → fixed-width sliding window,
**1200 characters with 200 characters of overlap**. No sentence-boundary
awareness, no de-duplication, no header/footer stripping. `doc_id` is the source
filename stem (`petar_2017_graph_attention_networks`), never a UUID, so a model
can reason about what it has already read without a lookup table.

---

## 3. Quality caveats

These are the parts a reader should discount, stated before they are found.

### 3.1 Section extraction is a font-size heuristic, not GROBID

`_is_heading` in `scripts/build_fixtures.py` accepts a line as a heading when it
is (a) the first line of its layout block, (b) set at least 0.5 pt larger than
the body font, (c) between 2 and 90 characters, (d) free of maths glyphs and
slashes, and (e) starting with a capital or a section number. Numbered headings
split across two lines by the ICLR LaTeX template ("3" + "GENERALIZATION-…")
are re-joined.

Consequences, all of them real:

- **Top-level sections only.** An earlier version also accepted bold-at-body-size
  lines, which recovers genuine subsections ("Unique features of the NEKM") but
  also admits algorithm keywords (`end for`, `else`), table column headers
  (`MSE`, `validation set`), run-in emphasis (`Dataset:`) and equation
  fragments. That branch was removed. The 28 bundled sections are the 28
  top-level sections; subsection structure is **absent**, not merely coarse.
- **Titles are stored bare, with the numbering kept alongside.** `title` is
  `"INTRODUCTION"`; `raw_title` is `"1 INTRODUCTION"`. **22 of the 28 sections
  carried a label** and were normalized. This is a comparability fix, not
  cosmetics: GROBID emits bare titles and `get_section` resolves by
  exact-or-casefold, so numbered titles here would make the same model action
  succeed under one adapter and raise `ToolError` under the other — landing
  straight in the published Phase A tool-error rate, error-recovery rate and
  steps-to-completion. The label is captured at the point the two heading lines
  are rejoined, where it is *known*, rather than regexed off the finished title
  afterwards, where it is not: appendix E of `kKRbAY4CXv` is genuinely titled
  "A REVIEW OF PINNS", and a regex would have eaten the article.
- **No duplicate titles in this bundle**, checked at build time and reported if
  any appear. GROBID's output for `cXs5md5wAq` does contain one ("CAN WE
  GENERALIZE", twice), so the handling lives in
  `Manuscript.addressable_sections`, shared by both adapters: a repeated title
  gets a `" (2)"`, `" (3)"` suffix in document order, `list_sections` shows the
  disambiguated names, and `raw_title` keeps the original. Nothing is dropped
  and nothing is merged — the alternative was one section becoming permanently
  unreachable behind a dict collision, with no error ever raised to say so.
- **Tuned on these three papers.** The thresholds were set by reading the
  candidate lists for exactly the manuscripts in the bundle. Assume it
  generalises poorly to another template.
- **Reading order is single-column.** PyMuPDF's block order is used as-is.
  These are single-column ICLR papers so it is correct here; it would not be for
  a two-column layout.
- **Figures, tables and equations survive as text, badly.** Displayed maths
  becomes mangled inline text, figure images are gone, and table cells are
  interleaved into the surrounding prose. `ManuscriptProfile.has_figures` /
  `has_tables` mean "the manuscript refers to figures/tables", not "the figures
  are available to read". Nothing downstream may treat them as the latter.
- **The bibliography is kept as a section.** `REFERENCES` is a normal, pageable
  section. `reference_count` is a regex count of comma- or paren-introduced
  4-digit years in it; on the one numeric-style bibliography in the bundle it
  gives 32 against 33 bracketed entries. It is an approximation used for triage
  and nothing scores on it.
- **Everything after the bibliography is retyped `appendix`** by position rather
  than by keyword, because "A BINET METHOD AND BI-GREENNET METHOD" would
  otherwise be typed `method`.

### 3.2 One reference PDF is unreadable

`friedman_2017_community_structure_follows_simple_assembly_rules_in_microbial_mic`
in the `cXs5md5wAq` corpus is a truncated download and PyMuPDF fails to open it
(`FileDataError: no objects found`). It is **named** in
`fixtures/corpora/cXs5md5wAq.json` under `unreadable_sources` and in
`index.json`, rather than silently skipped, so the counts above reconcile:
`cXs5md5wAq` has 9 reference PDFs on disk and 8 in the bundle.

### 3.3 The retrieval in the fixture adapter is BM25, not embeddings

`adapters/fixture/search.py` is Okapi BM25 (k1 = 1.5, b = 0.75) with stopword
removal, a 20 %-document-frequency ceiling on query terms, and a
minimum-should-match of 0.5. The real Noesis system retrieves against a pgvector
index over OpenAI embeddings. **Fixture-backed retrieval numbers are a floor on
the Noesis-backed adapter, not an estimate of it**, and the two must never be
mixed in one table — which is what `Domain.name` (`"fixture"`) exists to
prevent.

The df-ceiling and minimum-should-match rules are why a nonsense query returns
`[]` rather than whatever happened to share a common word with it. They are
thresholds, tuned by hand, not learned.

### 3.4 The citation port is a stub, not a quality oracle

`adapters/fixture/citation.py` decides "does reference X support claim Y" by
lexical overlap. That is a **topicality** test. It cannot distinguish support
from contradiction: a claim a paper explicitly refutes scores *high*, because
the words match. It exists to be the expensive tool the agent must ration while
being free, offline and deterministic, and it reports `cost_usd = 0.0` honestly
because it spends nothing.

Any accuracy figure computed against it is a figure about the harness, not about
citation checking, and must not appear in a results table without that sentence.

### 3.5 The labels are in the bundle, and must not reach the agent

`fixtures/manuscripts/<id>.json` carries the review units on the same object the
`DraftPort` reads, because the scorer needs them. That adjacency caused a real
defect: the first version of `FixtureDraft.profile` reported
`extra["review_unit_count"]` — the ground-truth finding count — and
`extra["decision"]` — the ICLR accept/reject outcome — in the profile the agent
reads before it has spent anything, and from which the Phase B orchestrator
sizes its worker pool. **Any recall- or findings-shaped number measured on
fixtures before this was removed is affected.** It was fixture-only; the
Noesis-backed adapter never reproduced it.

The rule now: a field may appear in `ManuscriptProfile` only if it is computable
from `sections` alone. `tests/test_fixture_adapter.py` enforces that
structurally — it rebuilds the profile from a label-stripped manuscript and
requires the two to be identical — so the *next* label-derived field fails
without anyone having to write a new assertion. A second test checks that no
port return contains a review unit's wording.

`venue` stays in `extra`: it is the submission target printed on the manuscript,
not a judgment of it.

### 3.6 What is not in the bundle

No embeddings (BM25 needs none, and shipping vectors would tie the bundle to one
embedding model). No `analysis`/`reviewer_panel_outputs` from Noesis's export
cache — the DAG's own output is not fixture data, it is the thing being compared
against, and it belongs to the Noesis-backed benchmark path. No PDFs. No
reviewer identities beyond the anonymous handles. No author or affiliation
metadata: the manuscripts are anonymous ICLR submissions and the front matter is
dropped before the first detected heading.

---

## 4. Licence

Harness code: MIT.

Fixture data: derived from publicly posted OpenReview ICLR 2024 reviews and from
open-access papers. Redistributed here as extracted text for research and
benchmarking. If you are an author or reviewer and want an item removed, open an
issue and it will be dropped from the bundle and regenerated.
