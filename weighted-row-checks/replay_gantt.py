"""Stress-test ParseBench JSON pairing on one synthetic ExtractBench Pro reference.

Use the pinned, public Gantt schedule and the 16 archived pipelines whose
charts_inside_documents.jsonl is under 1 MB. Only --fetch needs curl/network.
First score saved documents as-is. Then retain each week separately as a
controlled missing-row example. This does not compute leaderboard scores.
"""

import argparse
import json
import math
import subprocess
from hashlib import sha256
from pathlib import Path

from parse_bench.evaluation.metrics.extract.json_subset_match_metric import JsonSubsetMatchMetric

GT = "fdf734a4d241a011bb262948b90cd7fbdf9d9ed7"
RUNS = "1c10396f3bc8c9ae2e5fcf177bcebcf135f8f4a7"
REFERENCE = "tasks/gantt-schedule-board-01-268e1e085f/tests/reference.test.json"
EXAMPLE = "charts_inside_documents/gantt_schedule_board_01"
PIPELINES = (
    "claude_code_extract_opus_5_5_evidence",
    "claude_code_extract_sonnet_5_5_evidence",
    "codebuddy_extract_hy4_evidence",
    "codebuddy_extract_hy4_flash_evidence",
    "codex_code_extract_gpt_6_1_sol_low_evidence",
    "codex_code_extract_gpt_6_astra_xhigh_evidence",
    "codex_code_extract_gpt_6_luna_medium_evidence_prompt_opt",
    "extend_extract_operator",
    "gemini_cli_extract_gemini_4_argon_medium_thinking_vision_evidence",
    "gemini_cli_extract_gemini_4_hydrogen_high_thinking_vision_evidence",
    "llamaextract_agentic",
    "llamaextract_agentic_plus",
    "llamaextract_agentic_plus_max_effort",
    "llamaextract_cost_effective",
    "mistral_5_flash_extract_oneshot_structured_output_file",
    "mistral_5_nano_extract_oneshot_structured_output_file",
)


def inputs(cache, fetch):
    def read(repo, revision, name):
        path = cache / repo / name
        if fetch and not path.exists():
            url = f"https://huggingface.co/datasets/llamaindex/{repo}/resolve/{revision}/{name}"
            raw = subprocess.check_output(
                ["curl", "-q", "-fsSL", "--proto", "=https", "--max-filesize", "1000000", url]
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        return path.read_bytes()

    ref = read("ExtractBenchPro", GT, REFERENCE)
    assert sha256(ref).hexdigest() == "8238cef346571c02955b565835aa31822dddaf256f39bc3316108172a5e55b38"
    migration = read("ExtractBenchPro", GT, "split-name-migration.json")
    assert sha256(migration).hexdigest() == "857081855fcf5def79372380ae52bfc6279acd87761bd04a6d2a7f63d2af9873"
    ids = {r["old_id"]: r["id"] for r in json.loads(migration)["cases"]}
    assert ids[EXAMPLE] == "charts_and_maps/gantt_schedule_board_01"

    digest = sha256()
    predictions = {}
    for name in PIPELINES:
        raw = read("ExtractBenchPro-results", RUNS, f"results/{name}/charts_inside_documents.jsonl")
        digest.update(raw)
        records = map(json.loads, raw.splitlines())
        (row,) = (r for r in records if r["request"]["example_id"] == EXAMPLE)
        predictions[name] = row["output"]["extracted_data"]
    assert digest.hexdigest() == "09255bdf4368700430921dd97d66342d1935f4b9fb72e7543f3deb135dd8efb9"
    return json.loads(ref), predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Download missing files first, about 4 MB")
    parser.add_argument("--cache", type=Path, default=Path("external"))
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    ref, predictions = inputs(args.cache, args.fetch)
    schema = ref["data_schema"]
    expected = ref["expected_output"]
    item_schema = schema["properties"]["in_progress"]["items"]
    weeks = {row["week"]: row for row in expected["in_progress"]}
    # Each week has one numeric ID plus one string leaf per task.
    assert all(
        set(row) == {"week", "tasks"} and all(set(t) == {"task"} for t in row["tasks"]) for row in weeks.values()
    )
    weights = {k: 1 + len(row["tasks"]) for k, row in weeks.items()}
    assert weights == {18: 5, 32: 7}
    metric = JsonSubsetMatchMetric()

    def field_score(rows):
        return metric.compute(
            {"in_progress": expected["in_progress"]}, {"in_progress": rows}, data_schema=schema
        ).value

    intact = sha256()
    different = total = 0
    for name, output in predictions.items():
        rows = output["in_progress"]
        assert len(rows) == 2 and {row["week"] for row in rows} == weeks.keys()
        document = metric.compute(expected, output, data_schema=schema).value
        intact.update(f"{name} {document.hex()} {field_score(rows).hex()}\n".encode())

        for row in rows:
            # Fix the assignment independently by the retained week ID. Use
            # the production metric for the nested task list in both paths.
            key = row["week"]
            direct = metric.compute(weeks[key], row, data_schema=item_schema).value
            reference = direct * weights[key] / sum(weights.values())
            observed = field_score([row])
            total += 1
            if not math.isclose(observed, reference, rel_tol=0, abs_tol=1e-12):
                different += 1
                print(name, "week", key, "paired", observed, "by ID", reference)
    print("Unmodified document and field scores", len(predictions), "pipelines, SHA256", intact.hexdigest())
    print("Controlled deletions differing from matching by week", different, "of", total)


if __name__ == "__main__":
    main()
