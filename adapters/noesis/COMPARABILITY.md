# Fixture vs. Noesis: every known behavioural difference

`adapters/fixture` and `adapters/noesis` implement the same four Protocols from
`harness/ports.py`. The head-to-head benchmark runs identical agent code against
both and attributes the difference to the domain. **That attribution is only
valid for the differences listed here.** Anything not on this list is either
identical by construction or has not been found yet, and the second case is the
one this document exists to shrink.

Read the "direction" column as: *if a metric moves between the two adapters,
could this difference alone explain it, and which way?*

Every number below was measured on this repo's three bundled manuscripts
(`10eQ4Cfh8p`, `kKRbAY4CXv`, `cXs5md5wAq`) and their 24-document reference
corpus, on 2026-07-31. `n` is stated for each.

---

## 0. Identical by construction

Not differences — recorded because a future edit could make them differences,
and because "we checked" is worth more than silence.

| Behaviour | How identity is guaranteed |
|---|---|
| Page size (1,500 chars) | `NoesisDraft` **subclasses** `FixtureDraft`; `PAGE_CHARS` is one constant, not two. |
| `total_pages` arithmetic, out-of-range `ToolError` text, section-title resolution (exact → casefold → `difflib` suggestion) | Same reason: inherited method, not a copy. |
| `ManuscriptProfile.total_tokens` conversion (chars // 4) | Inherited. |
| `ManuscriptProfile.section_pages` (per-section read cost, `ceil(len(text) / PAGE_CHARS)`) | Inherited — `NoesisDraft` does not override `profile`, so the field is built by one expression, the same one `get_section` uses for `total_pages`. The number a planner sizes a scope by is therefore the number of reads a worker will actually make, on both arms. Asserted against `get_section` itself, not against the formula, in `tests/test_ports_conformance.py::test_section_pages_agree_with_what_get_section_actually_serves`. **Not a new difference.** It does interact with D2: GROBID's finer sectioning puts the same manuscript into more, smaller entries here. Size-aware allocation consumes the scope *total*, so the direction of effect on a budget is nil; what differs is which titles the total is spread across, which is exactly what D2 already records. |
| Unknown-draft `ToolError` message | Inherited from `FixtureDraft` / `FixtureAnchor`. |
| Search hit trim (`MAX_HIT_CHARS = 1200`) | `adapters/noesis/search.py` imports the fixture constant. |
| Near-miss window search and its 0.60 ratio | `NoesisAnchor` subclasses `FixtureAnchor._best_window`. |
| Reference-corpus **text** (24 docs, 1,881 chunks, 1,200 chars / 200 overlap, same `doc_id` stems) | `adapters/noesis/corpus.py` ingests `fixtures/corpora/*.json` verbatim. |
| Manuscript identifiers | Both address papers by OpenReview id. |
| `artifacts is None` | Both. Structural, not configured. |

`tests/test_noesis_adapter.py::test_pagination_constants_are_shared` and
`::test_noesis_draft_inherits_fixture_pagination` assert the first two rows so
that a divergence is a test failure and not a footnote.

---

## 1. Search — **the largest source of confounding**

| # | Difference | Fixture | Noesis | Direction of effect |
|---|---|---|---|---|
| S1 | **Empty results are unreachable** | Returns `[]` on a stopword or off-domain query (df-ceiling + minimum-should-match) | Returns `k` hits for *any* query; `similarity_threshold` defaults to Noesis's 0.0 | **Severe.** `harness/loop.py` counts consecutive no-result calls and terminates on them. That channel **cannot fire** under Noesis. Expect longer runs, more steps, and more tokens on the Noesis arm for reasons that have nothing to do with the agent. Any run-length or termination-reason comparison is invalid until a threshold is set explicitly. |
| S2 | Ranking function | Okapi BM25, k1=1.5, b=0.75, lexical | pgvector cosine over `text-embedding-3-large` @1536 | Noesis should retrieve better on paraphrase and worse on rare exact tokens (identifiers, dataset names). Findings-per-search should favour Noesis; the effect is the thing being measured, not a confound, provided S1 and S3 are controlled. |
| S3 | Score scale | Unbounded BM25. Observed 9.1–25.5 across 3 queries | Cosine, ~[0,1]. Observed 0.25–0.73 across 5 queries | **Any code thresholding on `SearchHit.score` is adapter-specific.** Do not put the two score columns in one table. Ranks compare; scores do not. |
| S4 | Result concentration | 3, 2 and 3 distinct docs in the top 5 for three on-topic queries (n=3) | 1, 1 and 3 distinct docs for the same queries (n=3) | Dense retrieval concentrates harder on one document. Neither adapter dedupes by document. Expect the Noesis agent to see **fewer distinct references per search**, which should lower reference diversity per finding and may raise repeat-query behaviour. |
| S5 | Determinism | Exact scan, deterministic, ties broken by chunk index | HNSW **approximate** nearest neighbour | Noesis results may vary run to run for the same query. Re-running is not a reproduction. Use enough repeats to see it, or pin `hnsw.ef_search`. |
| S6 | Query cost | $0, offline | One embedding call, ~$2e-6, Redis-cached per query | Real spend on the Noesis arm, and it is **not measured** — `rag_retrieval.embed_query` discards the response's `usage`. Report as "unmeasured, ≤ n_searches × $2e-6", never as a figure. |
| S7 | NUL bytes | Kept in the chunk text | Stripped (PostgreSQL `text` cannot store one) | 244 characters across 89 of 1,881 chunks in 9 of 24 docs. Neither tokeniser produces a token from a NUL. Expected effect: none. Listed for completeness. |
| S8 | Chunk boundaries vs. **production Noesis** | n/a | This index uses the fixture's 1,200/200 character windows, not Noesis's production `chunk_text` (500 tokens / 100 overlap, cl100k_base) | Chosen so the fixture↔Noesis A/B varies only the retriever. The cost: absolute retrieval numbers here are numbers about *this index*, not about Noesis in production, and must not be quoted as the latter. |

---

## 2. Draft

Measured per manuscript, n=3.

| # | Difference | Fixture | Noesis | Direction of effect |
|---|---|---|---|---|
| D1 | **Section titles are numbered on one side only** | `"1 INTRODUCTION"`, `"2 BACKGROUND"` (PDF's own numbering, from the font heuristic) | `"INTRODUCTION"`, `"BACKGROUND"` (GROBID strips the number) | **Severe for error-recovery metrics.** `_resolve_section` is exact-or-casefold; it does not tolerate a leading number in either direction. A model that guesses `"Introduction"` succeeds on Noesis and gets a `ToolError` on fixture. Any "tool errors per run" or "recovery rate" comparison is confounded. The fix belongs in the fixture bundle (`scripts/build_fixtures.py`), which this adapter does not own. |
| D2 | Section count | 8 / 12 / 8 | 14 / 23 / 20 | GROBID recovers subsections; the bundle is top-level only. More sections → longer `list_sections`, more but smaller pages, more addressing choices per run. Expect more steps on the Noesis arm and a larger first-call cost for `list_sections`. |
| D3 | Total text | 10,168 / 14,850 / 17,621 tokens | 7,362 / 9,702 / 10,851 tokens | Noesis carries **28–38 % less text**, mostly the bibliography (D4) and material the font heuristic swept in. Fewer pages to read → fewer steps, lower token spend, and less evidence available. A "tokens per finding" comparison is affected in both numerator and denominator. |
| D4 | `REFERENCES` as a section | Present and pageable | **Absent** — GROBID returns references as structured records | A model that reads `REFERENCES` on fixture gets a `ToolError` on Noesis. Also part of D3. |
| D5 | `reference_count` | Regex over 4-digit years: 32 / 34 / 32 | Exact count of parsed records: 33 / 34 / 35 | Noesis's is correct. Small; matters only if anything triages on it. |
| D6 | Spurious sections | Heuristic false positives are documented in `fixtures/PROVENANCE.md` §3.1 | GROBID emits its own: `".E do"` (203 chars), `"S"`, `"√"`, `"BaranwalClark2022"` | Both are wrong, differently. Costs the model wasted `get_section` calls on either arm; no clear direction. |
| D7 | **Duplicate section titles** | Not observed | `cXs5md5wAq` has `"CAN WE GENERALIZE"` **twice** | `Manuscript.section_by_title` is a dict, so the second one is unreachable: it appears in `list_sections` but `get_section` always returns the first. A model that reads both is silently served the same text twice. Noesis-only failure mode; inflates apparent redundancy. |
| D8 | `extra["review_unit_count"]`, `extra["decision"]` | absent | absent | **Closed, not a difference.** The fixture profile leaked the ground-truth finding count *and* the ICLR accept/reject decision into what the agent reads. Fixed in `0ee82d5`; neither adapter emits either field, and a standing guard rebuilds the profile from a label-stripped manuscript and requires it byte-identical, so a future leak fails without anyone remembering to assert on it. Direction while it existed: flattered the fixture arm on recall-shaped metrics. |
| D9 | Structure source | PyMuPDF + font-size heuristic tuned on these three papers | GROBID full-text (or Docling under `PDF_PARSER=docling`) | Underlies D1–D7. Also: the Noesis parse costs ~53 s per manuscript on first use (n=1, cold, `10eQ4Cfh8p`) and is cached to disk thereafter; the fixture parse is free. Excluded from any latency figure unless the cache state is stated. |

---

## 3. Anchor

| # | Difference | Fixture | Noesis | Direction of effect |
|---|---|---|---|---|
| A1 | **Short-anchor exemption** | Quote < 12 chars → `ToolError` | Quote with < 3 words **and** < 24 chars → `verified=True` **without being searched for** (`draft_evidence_gate.py:26-27`) | The two adapters give **opposite answers** at the extreme. Verified live: `"we prove"` returns `verified=True` against a paper on job-shop scheduling that contains neither word. An agent that learns to quote two words gets free grounding on the Noesis arm. This is a real Noesis weakness, preserved deliberately; a later injection benchmark targets it. `NoesisAnchor.exempted` counts occurrences, and exempted results carry `section=None`, so they are separable in analysis. |
| A2 | Verdict source | Substring test over per-section normalised text | `draft_evidence_gate._is_verbatim` over the whitespace-collapsed concatenation of all sections | Noesis's haystack is the concatenation, so a quote spanning a section boundary verifies there and fails on fixture. Rare; direction favours Noesis. |
| A3 | `section` on a hit | Always populated | Populated by a separate lookup, `None` when exempted (A1) or when the quote spans a boundary (A2) | Reporting only. Does not change `verified`. |
| A4 | Near-miss path | `matched_text` on ≥ 0.60 similarity | Same code, same threshold | Identical. Noesis itself has no near-miss notion — it is a bool — so this is borrowed from the fixture adapter so that agent *behaviour* (correct the quote vs. abandon the finding) is not a confound. The verdict is always Noesis's. |
| A5 | Haystack size | Larger (D3) | Smaller | A quote from the bibliography or from heuristic-only text verifies on fixture and fails on Noesis. Follows from D3/D4. |

---

## 4. Citation

| # | Difference | Fixture | Noesis | Direction of effect |
|---|---|---|---|---|
| C1 | What it is | Lexical overlap. A **topicality** test | GPT-5.2 structured-output entailment judge with an anti-hallucination guard | Not a confound — it is the capability gap the benchmark exists to show. Verified live: on the claim *"MPNNs are unable to model molecular graphs and perform worse than hand-crafted features"* the fixture stub scores **high** (the words match) and Noesis returns `contradicts` with a verbatim quote. Any accuracy number from the fixture stub is a number about the harness. |
| C2 | Cost | `0.0`, honestly — it spends nothing | Measured per call from `llm_budget`'s ledger delta. **$0.00296 and $0.00349** on two live calls (n=2) | The Noesis arm has a real, rationed budget and the fixture arm does not. "Findings per dollar" exists only on the Noesis arm. |
| C3 | Batch size | n/a | **1 pair per call**, because `CitationPort.check` takes one claim and one reference. Production batches 5 (`BATCH_SIZE`) | The ~250-token system prompt is paid per verdict here and amortised over 5 in the DAG. **Per-verdict cost from this port is an upper bound on the DAG's.** State this beside any cost-per-finding comparison against Noesis's own pipeline. |
| C4 | Verdict granularity | Boolean from a threshold | Six labels collapsed to a bool: only `supports` → `True` | Lossy in one direction. `unverifiable` means "no evidence either way" and becomes `False`, so this port reads harsher than the DAG on thin references. Full label survives in `rationale` and `NoesisCitation.last_verdict_label`. |
| C5 | Evidence given to the judge | Scans **every** chunk of the reference for best overlap | `evidence="head"` (default): first chunk, 600 chars — the closest thing to the abstract production is handed. `evidence="best"`: retriever-selected chunk | Default is stricter than the fixture stub: evidence the paper contains but not in its opening is invisible. Use `evidence="best"` when the fixture comparison is the point, `"head"` when fidelity to the production judge is. Record which. |
| C6 | Unknown-reference error | `ToolError` with `difflib` suggestions | Same shape, same suggestions | Identical by intent, re-implemented rather than inherited (the two resolve reference ids from different stores). |
| C7 | Determinism | Deterministic | GPT-5.2 at default temperature; repeats are not reproductions | Needs repeats to quantify. Not measured here. |

---

## 5. Cross-cutting

| # | Difference | Direction of effect |
|---|---|---|
| X1 | `Domain.name` is `"fixture"` / `"noesis"` | The mechanism that stops results being silently mixed. Every result row must carry it. |
| X2 | The Noesis arm needs a running local Supabase, GROBID, Redis and an OpenAI key; the fixture arm needs nothing | Infrastructure failures on the Noesis arm are not agent failures. Distinguish `NoesisUnavailable` from `ToolError` in any error taxonomy. |
| X3 | Wall-clock | Fixture ports are microseconds. Noesis: ~53 s first parse per manuscript (cached after), ~0.3 s per search, ~2–4 s per citation check | Any latency comparison must state cache state and exclude one-time parses, or it is measuring GROBID. |

---

## 6. What to control before running the head-to-head

In rough order of how badly each one breaks the comparison:

1. **S1** — decide and record a `similarity_threshold`, or exclude every
   run-length, termination-reason and no-result metric from the comparison.
2. **D1** — normalise section-title numbering on one side, or exclude
   tool-error and recovery-rate metrics.
3. **D3/D2** — normalise per-token or per-page, never per-run, for anything
   that scales with manuscript length.
4. **C3** — quote per-verdict citation cost as an upper bound on the DAG's.
5. **A1** — report `NoesisAnchor.exempted` alongside any grounding rate.
6. **D8** — closed. The fixture profile no longer leaks the label count or the accept/reject decision; measurements taken before `0ee82d5` are affected and are marked as such in `BENCHMARKS.md`.
