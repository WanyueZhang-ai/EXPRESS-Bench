# Intern-Decision Full-Call Experiments Implementation Plan

> **For agentic workers:** Execute inline in this isolated worktree. Write a failing test before each behavior change and verify it passes before proceeding.

**Goal:** Provide two Fine-EQA evaluation variants that replace room selection, stopping, and EAC judging with Intern-Decision-4B, while final QA uses either Intern checkpoint free generation or Qwen3.5-4B fallback; launch the fallback variant.

**Architecture:** Keep Prismatic perception and TSDF navigation from the completed Qwen3.5 run. Add one reusable Intern model runtime per worker with typed methods for region selection, stop, answer, and EAC. Select the answer backend by config; use separate configurations and output directories so the prior run remains intact.

**Tech Stack:** Python 3.12, Transformers 5.14.1, Intern-Decision checkpoint `inference.py`, Habitat/Prismatic, unittest, existing multi-GPU parallel runner.

---

### Task 1: Isolate and reproduce the prior run

**Files:** `main.py`, `gpt.py`, local scene symlinks.

- [ ] Copy frozen `main.py` and `gpt.py` from `EXPRESS-Bench-runs/qwen35-4b-full-20261128/code_snapshot/` into this worktree.
- [ ] Link the local HM3D scene and episode assets under `data/` without copying 87 GB.
- [ ] Verify the existing Intern unit tests and Qwen device tests in the worktree with `/ssd/wyzhang/miniconda3/envs/express-intern/bin/python -m unittest`.

### Task 2: Add the Intern task adapter

**Files:** Create `InternDecision_scripts/full_call_backend.py`; test `tests/test_intern_full_call_backend.py`.

- [ ] Write failing tests for region top candidates, yes/no stop, EAC score formatting, and no gold answer in online prompts.
- [ ] Run them and confirm feature-missing failures.
- [ ] Implement a single `InternDecisionEngine` instance per worker and typed methods. Region scores use batched binary `noul` fields over room names; stop uses `noul`; EAC uses two `choice` fields with grounding `0/0.5/1` and accuracy `1..5`.
- [ ] Rerun targeted tests and confirm zero failures.

### Task 3: Add two final-answer backends

**Files:** Modify `InternDecision_scripts/full_call_backend.py`; test `tests/test_intern_full_call_backend.py`.

- [ ] Write failing tests for Qwen fallback and Intern checkpoint free generation, both with the current image and with the no-image budget case.
- [ ] Verify failures, then implement `answer_backend: qwen3_5` and `answer_backend: intern_generate`.
- [ ] Intern free generation reuses the checkpoint's loaded model and processor; it never instantiates the original Qwen model. Qwen fallback is explicit and recorded in episode metadata.
- [ ] Verify tests and reject malformed/empty answer outputs without silently changing backends.

### Task 4: Wire the main loop and configurations

**Files:** Modify `main.py`; create `InternDecision_scripts/config_intern_full_generate_qa.yaml` and `InternDecision_scripts/config_intern_full_qwen_qa.yaml`; test `tests/test_intern_full_call_backend.py` plus one-question runtime smoke.

- [ ] Write failing tests proving every baseline Qwen call site is routed through the configured backend and EAC remains parseable by `evaluation.score`.
- [ ] Verify failures; wire room selection, stop, answer paths, and EAC through the adapter while leaving Prismatic/TSDF unchanged.
- [ ] Keep prior configs and baseline path working. Use dedicated output directories and fail closed for Intern decision/judge errors.
- [ ] Run targeted and relevant regression tests.

### Task 5: Smoke, archive metadata, launch fallback run

**Files:** Create experiment manifests/start scripts under `/ssd/wyzhang/EXPRESS-Bench-runs/intern-all-calls-20261129/`.

- [ ] Verify a one-question fallback smoke and a one-question Intern-generate smoke on local assets; inspect result fields, backend provenance, model load behavior, and EAC format.
- [ ] Run a small multi-type smoke if the one-question checks reveal no failure.
- [ ] Record code/config/model hashes and exact launcher in separate run manifests.
- [ ] Start the multi-GPU full evaluation for `config_intern_full_qwen_qa.yaml`, confirm all worker processes and fresh progress files, and record the process handle/log locations.
- [ ] Keep the Intern-generate variant implemented and smoke-tested for a later full run.
