# Local LLM Canonical Workflow Rules

## Goal
This repository performs zero-API, deterministic GitHub Issue triage using a local Ollama model (`gemma3:4b`) wrapped in a language-agnostic canonical machine core (`v5_canonical`).

## Single Source of Truth
1. All deterministic pre-gates, canonical schemas, signal extractors, post-gates, and TR/EN renderers live exclusively in `engine/triage_engine.py`.
2. Never duplicate engine logic inside `.github/workflows/*.yml`. Both `ai-issue-ozet.yml` and `eval/run_eval.py` must import or invoke `engine/triage_engine.py`.

## Change & Verification Loop
1. Run zero-latency deterministic unit tests first:
   `python3 -m unittest discover -s tests -v`
2. If local Ollama is running, run local eval:
   `PROMPT_VERSION=v5_canonical python3 eval/run_eval.py`
3. Push and verify on GitHub Actions:
   - `git push origin main`
   - `gh workflow run eval-llm.yml -f model=gemma3:4b -f prompt_version=v5_canonical -f cases_path=eval/cases.json`
   - `gh workflow run eval-llm.yml -f model=gemma3:4b -f prompt_version=v5_canonical -f cases_path=eval/holdout_cases.json`
   - `gh workflow run eval-llm.yml -f model=gemma3:4b -f prompt_version=v5_canonical -f cases_path=eval/cases_en.json`
