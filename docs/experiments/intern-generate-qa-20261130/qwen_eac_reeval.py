"""Re-score saved Intern-run answers with the original Qwen3.5 EAC prompt.

Navigation, final images, and generated answers are read from the completed run.
Each GPU worker checkpoints one JSON line per question so a run can be resumed.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import time

from safe_result_reader import read_rows


RUN_DIR = Path(__file__).resolve().parent
RAW_DIR = Path("/tmp/express-intern-full-generate-qa-20261130")
WORKTREE = Path("/ssd/wyzhang/.config/superpowers/worktrees/EXPRESS-Bench/intern-all-backends-20261129")
OUTPUT_DIR = RUN_DIR / "qwen_eac_reeval"
GPU_IDS = (0, 1, 2, 3, 5, 6, 7)
PROMPT = WORKTREE / "prompt/evaluation.txt"
MODEL = Path("/ssd/wyzhang/all_models/Qwen3.5-4B")


def shard_dir(worker: int) -> Path:
    return RAW_DIR / "shards" / f"worker_{worker:02d}"


def score_file(worker: int) -> Path:
    return OUTPUT_DIR / f"worker_{worker:02d}.jsonl"


def read_scores(worker: int) -> dict[int, dict]:
    path = score_file(worker)
    if not path.exists():
        return {}
    scores = {}
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        index = int(record["question_ind"])
        if index in scores:
            raise ValueError(f"Duplicate score in {path}:{line_number}: {index}")
        scores[index] = record
    return scores


def parse_eac(mark: str) -> tuple[float, int]:
    text = mark.replace("Your mark:", "").strip()

    def parse_pair(value: str) -> tuple[float, int]:
        fields = value.strip().split(",")
        if len(fields) != 2:
            raise ValueError(f"Expected two comma-separated EAC scores, got {mark!r}")
        return float(fields[0]), int(fields[1])

    try:
        parsed = [parse_pair(copy) for copy in text.split("</think>")]
    except ValueError:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if len(lines) < 3:
            raise
        parsed = [parse_pair(lines[0]), parse_pair(lines[-1])]
    if len(set(parsed)) != 1:
        raise ValueError(f"Conflicting repeated EAC scores: {mark!r}")
    if parsed[0][0] not in (0, 0.5, 1) or parsed[0][1] not in range(6):
        raise ValueError(f"EAC score outside supported range: {mark!r}")
    return parsed[0]


def check_inputs() -> None:
    source = read_rows(RUN_DIR / "results.pkl")
    source_by_index = {int(row["question_ind"]): row for row in source}
    indices = set(source_by_index)
    if len(source) != 2044 or indices != set(range(2044)):
        raise ValueError("Merged source results do not contain exactly indices 0..2043")
    seen = set()
    missing = []
    for worker in range(len(GPU_IDS)):
        shard = shard_dir(worker)
        for row in read_rows(shard / "results.pkl"):
            index = int(row["question_ind"])
            if index in seen:
                raise ValueError(f"Question {index} occurs in more than one shard")
            seen.add(index)
            if row != source_by_index.get(index):
                raise ValueError(f"Shard result differs from merged result at question {index}")
            image = shard / str(index) / f"{row['cnt_step']}.png"
            if not image.is_file():
                missing.append(str(image))
    if seen != indices or missing:
        raise ValueError(f"Shard index mismatch or missing images: {missing[:5]}")
    print(f"Input check passed: {len(source)} results and {len(seen)} final images", flush=True)


def run_worker(worker: int) -> None:
    sys.path.insert(0, str(WORKTREE))
    from gpt import qwen3_5

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    shard = shard_dir(worker)
    rows = read_rows(shard / "results.pkl")
    existing = read_scores(worker)
    expected = {int(row["question_ind"]) for row in rows}
    if not set(existing).issubset(expected):
        raise ValueError(f"Score file contains indices outside worker {worker}")
    print(f"worker={worker} gpu={GPU_IDS[worker]} resume={len(existing)}/{len(rows)}", flush=True)
    with score_file(worker).open("a", encoding="utf-8") as output:
        for position, row in enumerate(rows, start=1):
            index = int(row["question_ind"])
            if index in existing:
                continue
            image = shard / str(index) / f"{row['cnt_step']}.png"
            if not image.is_file():
                raise FileNotFoundError(image)
            text = (
                f"Question: {row['question']}\n"
                f"Answer: {row['answer']}\n"
                f"Response: {row['gen_answer']}\n"
                "Your mark: "
            )
            started = time.monotonic()
            mark = qwen3_5(str(PROMPT), text, str(image), device="cuda:0")
            record = {
                "question_ind": index,
                "EAC": mark,
                "seconds": round(time.monotonic() - started, 3),
            }
            try:
                grounding, accuracy = parse_eac(mark)
                record["grounding"] = grounding
                record["accuracy"] = accuracy
            except (TypeError, ValueError) as exc:
                record["parse_error"] = str(exc)
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()
            if position % 10 == 0 or position == len(rows):
                print(f"worker={worker} completed={position}/{len(rows)}", flush=True)
    print(f"worker={worker} finished", flush=True)


def write_atomic(path: Path, data: bytes) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def aggregate() -> None:
    sys.path.insert(0, str(WORKTREE))
    from evaluation import score

    all_scores = {}
    for worker in range(len(GPU_IDS)):
        expected = {int(row["question_ind"]) for row in read_rows(shard_dir(worker) / "results.pkl")}
        actual = read_scores(worker)
        if set(actual) != expected:
            raise ValueError(f"Worker {worker} has {len(actual)}/{len(expected)} scores")
        overlap = set(actual) & set(all_scores)
        if overlap:
            raise ValueError(f"Duplicate scores across workers: {sorted(overlap)[:5]}")
        all_scores.update(actual)
    parsed = {}
    invalid = []
    for index, record in all_scores.items():
        try:
            parsed[index] = parse_eac(record["EAC"])
        except (TypeError, ValueError):
            invalid.append(index)
    if invalid:
        raise ValueError(f"Unparseable Qwen EAC scores for questions {sorted(invalid)[:20]}")
    noncanonical = sorted(
        index for index, record in all_scores.items()
        if re.fullmatch(r"\s*(?:0(?:\.0)?|0\.5|1(?:\.0)?)\s*,\s*[0-5]\s*", record["EAC"]) is None
    )
    for index, (grounding, accuracy) in parsed.items():
        record = all_scores[index]
        record.pop("parse_error", None)
        record["grounding"] = grounding
        record["accuracy"] = accuracy
        if index in noncanonical:
            record["format_note"] = "Noncanonical output; matching score pairs accepted"

    original = read_rows(RUN_DIR / "results.pkl")
    if len(original) != len(all_scores) or {int(r["question_ind"]) for r in original} != set(all_scores):
        raise ValueError("Merged scores do not match the source results")
    rescored = [
        dict(row, EAC=f"{parsed[int(row['question_ind'])][0]:g},{parsed[int(row['question_ind'])][1]}")
        for row in original
    ]
    metrics = dict(zip(("C", "C_star", "E_path", "d_T"), map(float, score(rescored))))
    accuracy_counts = Counter(str(accuracy) for _, accuracy in parsed.values())
    grounding_counts = Counter(str(grounding) for grounding, _ in parsed.values())
    summary = {
        "source_results": str(RUN_DIR / "results.pkl"),
        "source_results_sha256": hashlib.sha256((RUN_DIR / "results.pkl").read_bytes()).hexdigest(),
        "scoring_model": str(MODEL),
        "scoring_prompt": str(PROMPT),
        "scoring_prompt_sha256": hashlib.sha256(PROMPT.read_bytes()).hexdigest(),
        "result_count": len(rescored),
        "worker_count": len(GPU_IDS),
        "repeated_think_marker_count": sum("</think>" in record["EAC"] for record in all_scores.values()),
        "noncanonical_output_indices": noncanonical,
        "accuracy_zero_count": accuracy_counts["0"],
        "accuracy_histogram": dict(sorted(accuracy_counts.items())),
        "grounding_histogram": dict(sorted(grounding_counts.items())),
        "metrics": metrics,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_atomic(
        OUTPUT_DIR / "results_qwen_eac.jsonl",
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rescored).encode(),
    )
    write_atomic(OUTPUT_DIR / "summary.json", (json.dumps(summary, ensure_ascii=False, indent=2) + "\n").encode())
    write_atomic(
        OUTPUT_DIR / "scores.jsonl",
        "".join(json.dumps(all_scores[i], ensure_ascii=False) + "\n" for i in sorted(all_scores)).encode(),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def run_all() -> None:
    check_inputs()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    processes = []
    for worker, gpu in enumerate(GPU_IDS):
        env = os.environ.copy()
        env.update({
            "CUDA_VISIBLE_DEVICES": str(gpu),
            "PYTHONNOUSERSITE": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "QWEN3_5_MODEL_PATH": str(MODEL),
            "LD_LIBRARY_PATH": "/ssd/wyzhang/miniconda3/envs/express-intern/lib",
        })
        log = (OUTPUT_DIR / f"worker_{worker:02d}.log").open("a", encoding="utf-8")
        process = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "worker", str(worker)],
            cwd=WORKTREE,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        log.close()
        processes.append(process)
        print(f"started worker={worker} gpu={gpu} pid={process.pid}", flush=True)
    while any(process.poll() is None for process in processes):
        counts = [len(read_scores(worker)) for worker in range(len(GPU_IDS))]
        print(f"Qwen EAC progress: {sum(counts)}/2044 by worker={counts}", flush=True)
        time.sleep(60)
    failures = [(worker, process.returncode) for worker, process in enumerate(processes) if process.returncode]
    if failures:
        raise RuntimeError(f"Qwen EAC workers failed: {failures}; rerun to resume")
    aggregate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("check", "worker", "run", "aggregate"))
    parser.add_argument("worker", nargs="?", type=int)
    arguments = parser.parse_args()
    if arguments.command == "check":
        check_inputs()
    elif arguments.command == "worker":
        if arguments.worker is None or arguments.worker not in range(len(GPU_IDS)):
            parser.error("worker must be 0..6")
        run_worker(arguments.worker)
    elif arguments.command == "run":
        run_all()
    else:
        aggregate()
