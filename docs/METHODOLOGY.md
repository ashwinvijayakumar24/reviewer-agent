# Methodology

How the numbers in this repo are produced, and the rules they follow.

## What the labels are

The labels come from public ICLR 2024 peer reviews on OpenReview, for three
submissions that were all rejected. Reviewers are anonymous in the source and appear
here only as `anon1` to `anon4`.

The wording is the reviewers'. The division into 212 separate points (157 weaknesses
and 55 questions) was done by `gpt-5.2`. A different division would change every
recall number, so the accurate name is "human reviews, segmented by a model".

Not every point can be matched. A later pass in Noesis sorted all 212
([`CEILING.md`](https://github.com/ashwinvijayakumar24/noesis/blob/master/scripts/eval/ceiling/CEILING.md)):
76 describe a defect that can be found by reading the manuscript, and 27 are
fragments created by the segmentation. Results should be read against both 212 and
76 where both are available.

[`fixtures/PROVENANCE.md`](../fixtures/PROVENANCE.md) has the full history of the data.

## How a match is scored

Noesis's matcher compares each finding with each review point in two steps. An
embedding similarity cutoff drops unlikely pairs, then `gpt-5.2` decides whether the
remaining pairs raise the same concern. Severity-weighted recall is the weight of the
matched points divided by the total weight, where the weight comes from the
reviewer's own rating and confidence.

## The matching threshold

The first comparisons used a similarity cutoff of 0.55. The source had a comment
saying it should be calibrated, and that had not been done. A calibration on 266
labelled pairs
([`CALIBRATION.md`](https://github.com/ashwinvijayakumar24/noesis/blob/master/scripts/eval/ceiling/CALIBRATION.md))
found that 0.55 let through only 20% of true matches. The adopted value is 0.44,
which lets through an estimated 84% (95% interval 63% to 95%).

Points matched, out of 212:

| Findings scored | Cutoff | Single agent | Orchestrated | Noesis pipeline |
|---|---:|---:|---:|---:|
| Original comparison runs | 0.55 | 2 | 19 | 21 |
| Original comparison runs | 0.45 | 11 | 50 | 60 |
| Larger pooled set, 201 findings | 0.44 | 24 | not available | 61 |

- The README uses the 0.45 row. It is the only one near the calibrated value that
  covers all three systems.
- The orchestrated findings were not saved as text, so they cannot be scored at 0.44.
  Lowering the cutoff can only add matches, so the count there would be at least 50.
- The last row uses a different set of findings. Do not subtract it from the others.
- At 0.44 the pipeline matched 29 of the 76 findable points and the single agent
  matched 12.
- The judge does not always agree with itself, so each count carries a band of about
  10%.

The longer documents were written before the calibration. They keep their original
tables, with dated correction notes beside them.

## House rules for every number in this repo

- No metric appears without its sample size.
- Recall at k is reported against the highest value it could reach, or as `unknown`.
- Result files are append-only and keyed by a hash of the configuration. Runs with
  different hashes are different measurements and are not subtracted from each other.
- Costs are shown as a lower bound (`>=`) if any call could not be priced.
- A guard that has never been seen firing in the logs is not claimed as a working
  capability. Its rate is published, including when it is zero.
- Negative results are published.

## Reading the longer documents

`BENCHMARKS.md`, the two `HEADTOHEAD` files and the injection reports are working
records. Short codes in them such as `W1`, `A1`, `C3` and `CEIL` name the piece of
work that produced a measurement. "DAG" (directed acyclic graph) means the Noesis
pipeline.
