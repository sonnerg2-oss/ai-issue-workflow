# Local LLM Canonical Issue Triage (`v5_canonical`)

Zero-API, deterministic GitHub Issue triage running on standard GitHub Actions CPU runners (`ubuntu-latest`) with Ollama (`gemma3:4b`).

## Architecture: Machine Core, Human Edge

Instead of coupling prompts and filters to Turkish free-text sentences, `v5_canonical` separates **internal machine state** from **presentation**:

1. **Pre-Gate (`0 ms`):** Short, anchor-free vague issues are locked deterministically as `NEEDS_INFO` / `UNKNOWN` without invoking the LLM.
2. **Canonical LLM Layer (`gemma3:4b`, `temperature=0.0`):** Concise English system prompt + strict ASCII JSON enum schema:
   - `category`: `BUG | FEATURE | QUESTION | NEEDS_INFO`
   - `priority`: `HIGH | MEDIUM | LOW | UNKNOWN`
   - `missing_signals`: `ENV | OS | SERVER | ERROR_CODE | TIMEOUT | VERSION | BROWSER | FILE_FORMAT | DATABASE | FILE_SIZE | COMPONENT | REPRO_STEPS | LOGS`
3. **Post-Gate (`0 ms`):** Removes already-provided context via **mathematical set difference** (`model_missing - detected_signals`) and applies deterministic boundary calibration.
4. **Edge Localization (`tr` / `en`):** Maps canonical codes to Turkish or English Markdown comments and GitHub labels (`bug`, `enhancement`, `question`, `needs-info`) at the final step.

## Repository Layout

- `engine/triage_engine.py` — Single source of truth (CLI + importable module, zero external dependencies).
- `.github/workflows/ai-issue-ozet.yml` — Live issue triage workflow (also reusable via `workflow_call`).
- `.github/workflows/eval-llm.yml` — Automated benchmark workflow with model caching and artifact upload.
- `eval/run_eval.py` — Benchmark runner supporting Turkish (`cases.json`, `holdout_cases.json`) and English (`cases_en.json`) datasets.
- `tests/test_engine_deterministic.py` — Zero-latency unit tests for all 26 test cases.

## Quick Start

```bash
# 1. Run deterministic unit tests (0 ms, no Ollama required)
python3 -m unittest discover -s tests -v

# 2. Run local evaluation against Ollama
MODEL_NAME=gemma3:4b PROMPT_VERSION=v5_canonical CASES_PATH=eval/cases.json python3 eval/run_eval.py
```

## Reusable Workflow (Other Repositories)

```yaml
name: Automated Issue Triage
on:
  issues:
    types: [opened]

jobs:
  triage:
    uses: sonnerg2-oss/ai-issue-workflow/.github/workflows/ai-issue-ozet.yml@main
    with:
      model: gemma3:4b
      lang: tr
    permissions:
      issues: write
```
