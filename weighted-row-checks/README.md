# ParseBench JSON row pairing

The baseline is [ParseBench 565cf06](https://github.com/run-llama/ParseBench/blob/565cf06b5c89250e128308a3c10a682da076f2ae/src/parse_bench/evaluation/metrics/extract/json_subset_match.py#L294-L353). When a prediction has fewer rows than the reference, every unpaired reference row loses all of its leaf credit. The baseline assignment counts mismatches for paired rows alone. To include the omitted rows in the objective, begin with every reference leaf counted as missing. Pairing row i with prediction j then changes the cost by the mismatches in the pair minus the number of leaves in i. The patch uses this difference in weighted mode when predictions are shorter.

## Run on both revisions

Use a ParseBench checkout with its runtime dependencies installed. Keep both scripts outside the checkout and use the same Python environment for both runs. The tested environment used Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, autoevals 0.1.0 and polyleven 0.12.0.

```sh
export PYTHONPATH="$PWD/src"
python /path/to/check_weighted_rows.py
python /path/to/replay_gantt.py --fetch --cache /path/to/cache
python /path/to/replay_gantt.py --cache /path/to/cache
```

Only the first replay with an empty cache needs network access and curl. It downloads about 4 MB of public JSON data and verifies SHA-256 digests. The other checks work offline. No model, PDF or API key is needed.

## Independent check

`check_weighted_rows.py` enumerates all ordered lists of the indicated lengths. Each row has the first one, two or three keys from a, b, c. Each value is x or y. In this domain, string credit is exactly zero or one. The independent reference enumerates every one-to-one assignment with blanks for missing predictions, maximizes equal leaves, and divides by the total reference leaf count. Each printed digest covers all unweighted scores plus weighted scores where the prediction list has at least as many rows as the reference.

| Expected rows | Predicted rows | Maximum keys | Cases | Baseline discrepancies | Patched discrepancies |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 1 | 3 | 2,744 | 368 | 0 |
| 3 | 2 | 2 | 7,776 | 868 | 0 |
| 2 | 2 | 3 | 38,416 | 0 | 0 |
| 1 | 2 | 3 | 2,744 | 0 | 0 |
| 2 | 3 | 2 | 7,776 | 0 | 0 |

All five control digests are unchanged. The exhaustive claim applies only to these 59,456 flat, single-character cases. The production scorer still approximates assignment costs for partial-credit strings, numbers and nested lists. Its existing assignment size limit still applies.

## Public data and controlled deletions

`replay_gantt.py` uses a [synthetic Gantt schedule](https://huggingface.co/datasets/llamaindex/ExtractBenchPro/blob/fdf734a4d241a011bb262948b90cd7fbdf9d9ed7/tasks/gantt-schedule-board-01-268e1e085f/tests/reference.test.json) with two weeks of different sizes and [archived pipeline outputs](https://huggingface.co/datasets/llamaindex/ExtractBenchPro-results/tree/1c10396f3bc8c9ae2e5fcf177bcebcf135f8f4a7/results). Both sources are Apache-2.0. The script checks the [split migration](https://huggingface.co/datasets/llamaindex/ExtractBenchPro/blob/fdf734a4d241a011bb262948b90cd7fbdf9d9ed7/split-name-migration.json) and uses the 16 pipelines with a charts_inside_documents.jsonl file below 1,000,000 bytes at the pinned revision.

All 16 archived predictions contain both weeks. The intact document and in_progress field scores were identical across revisions. Next, the script keeps only one predicted week at a time, preserving its original contents. The comparison fixes the assignment by that week's explicit ID and reuses the same nested task scorer, weighting each week by its leaf count, five or seven out of twelve. Four of the 32 controlled deletions differ from this reference before the fix and none afterwards.

This is a targeted stress test of ParseBench's JSON accuracy metric using external inputs. The deleted rows are simulated. [ExtractBench Pro reports unified value F1](https://huggingface.co/datasets/llamaindex/ExtractBenchPro/blob/fdf734a4d241a011bb262948b90cd7fbdf9d9ed7/README.md), and these checks do not establish a change to either leaderboard.

Prepared with Codex.
