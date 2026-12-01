# Expanded EXPRESS-Bench Analysis Report Plan

**Goal:** Build one self-contained, offline HTML report with current metrics, setting descriptions, evidence-backed anomaly diagnoses, and real visual episode examples.

**Architecture:** Read durable per-question results and decision traces without modifying active runs. Aggregate metrics and diagnostic cohorts in a Python builder; render a standalone HTML file with embedded data, real RGB frames, and SVG paths from saved step positions.

**Tech Stack:** Python standard library, the repository's safe pickle reader, the existing Fine-EQA Python environment for selected trajectory coordinates, HTML/CSS/vanilla JavaScript.

---

### Task 1: Audit data and metric denominators

- [ ] Snapshot all active and completed conditions from per-question files.
- [ ] Verify C, C*, E_path, d_T, NPL, and strict accuracy against repository formulas.
- [ ] Explain finite goal-distance denominators with evidence from goal distance and shortest-path code.

### Task 2: Diagnose anomalies

- [ ] Count invalid_target by candidate availability and identify the exact validation rule.
- [ ] Quantify long decision_objects paths, paired examples, action mix, and step counts.
- [ ] Classify direct_actions zero-path episodes by stop, turns, and collisions.
- [ ] Check JEV API fallbacks and distinguish contaminated oracle comparisons.

### Task 3: Build report and real cases

- [ ] Test useful report invariants before implementation.
- [ ] Add a report builder and generate one HTML file with inline CSS, JavaScript, data, frames, and trajectory SVGs.
- [ ] Include at least one example per setting with source, question, reference answer, actual answer, images, and path metrics.

### Task 4: Verify artifact

- [ ] Check all metric rows and denominators against source data.
- [ ] Confirm embedded images and paths display without network or adjacent files.
- [ ] Run report tests and inspect the generated HTML visually.
