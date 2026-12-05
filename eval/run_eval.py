"""Benchmark runner for v5_canonical (machine-core) and v2_baseline."""

import json
import os
import re
import sys
from collections import Counter

# Ensure repo root is importable
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from engine.triage_engine import (
    CANONICAL_CATEGORIES,
    CANONICAL_PRIORITIES,
    CANONICAL_SIGNALS,
    CATEGORY_TO_CANONICAL,
    PRIORITY_TO_CANONICAL,
    build_canonical_payload,
    call_ollama,
    normalize_lower,
    render_localized,
    run_canonical_triage,
)

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/chat")
MODEL_NAME = os.environ.get("MODEL_NAME", "gemma3:4b")
PROMPT_VERSION = os.environ.get("PROMPT_VERSION", "v5_canonical")
CASES_PATH = os.environ.get("CASES_PATH", "eval/cases.json")
OUTPUT_LANG = os.environ.get("OUTPUT_LANG", "tr")


def evaluate_canonical_case(case: dict, parsed, err) -> dict:
    if err or not isinstance(parsed, dict):
        return {
            "schema_ok": False,
            "category_ok": False,
            "priority_ok": False,
            "format_ok": False,
            "context_ok": False,
            "score": 0,
            "notes": [err or "Empty response"],
        }

    notes = []
    category = parsed.get("category")
    priority = parsed.get("priority")
    summary = parsed.get("summary")
    missing_signals = parsed.get("missing_signals")

    schema_ok = (
        category in CANONICAL_CATEGORIES
        and priority in CANONICAL_PRIORITIES
        and isinstance(summary, list)
        and all(isinstance(x, str) and x.strip() for x in summary)
        and isinstance(missing_signals, list)
        and all(isinstance(x, str) and x in CANONICAL_SIGNALS for x in missing_signals)
    )
    if not schema_ok:
        notes.append("Schema/enum violation")

    exp_cat = CATEGORY_TO_CANONICAL.get(case["expected_category"], case["expected_category"])
    exp_pri = PRIORITY_TO_CANONICAL.get(case["expected_priority"], case["expected_priority"])

    category_ok = category == exp_cat
    if not category_ok:
        notes.append(f"Category mismatch ({category} != {exp_cat})")

    priority_ok = priority == exp_pri
    if not priority_ok:
        notes.append(f"Priority mismatch ({priority} != {exp_pri})")

    summary_len = len(summary) if isinstance(summary, list) else 0
    missing_len = len(missing_signals) if isinstance(missing_signals, list) else 0
    format_ok = (1 <= summary_len <= 3) and (missing_len <= 3)
    if exp_cat == "NEEDS_INFO" and missing_len == 0:
        format_ok = False
    if not format_ok:
        notes.append(f"Length constraint failed (summary={summary_len}, missing={missing_len})")

    # Context loyalty: check canonical forbidden_missing_signals AND legacy localized patterns
    context_ok = True
    forbidden_signals = set(case.get("forbidden_missing_signals") or [])
    if forbidden_signals and isinstance(missing_signals, list):
        overlap = forbidden_signals.intersection(missing_signals)
        if overlap:
            context_ok = False
            notes.append(f"Repeated known signal(s): {sorted(overlap)}")

    if context_ok and case.get("forbidden_missing_patterns") and isinstance(missing_signals, list):
        loc = render_localized(parsed, lang=OUTPUT_LANG)
        joined_tr, joined_asc = normalize_lower(" ".join(loc["missing_display"]))
        for pat in case["forbidden_missing_patterns"]:
            if re.search(pat, joined_tr, re.IGNORECASE) or re.search(pat, joined_asc, re.IGNORECASE):
                context_ok = False
                notes.append(f"Repeated known context (pattern: '{pat}')")
                break

    score = (
        (20 if schema_ok else 0)
        + (35 if category_ok else 0)
        + (20 if priority_ok else 0)
        + (10 if format_ok else 0)
        + (15 if context_ok else 0)
    )

    return {
        "schema_ok": schema_ok,
        "category_ok": category_ok,
        "priority_ok": priority_ok,
        "format_ok": format_ok,
        "context_ok": context_ok,
        "score": score,
        "notes": notes,
    }


def main():
    with open(CASES_PATH, "r", encoding="utf-8") as f:
        cases = json.load(f)

    results = []
    confusion = Counter()
    total_time = 0.0

    for idx, case in enumerate(cases, 1):
        print(f"[{idx}/{len(cases)}] Evaluating: {case['id']} - {case['title']}", flush=True)
        if PROMPT_VERSION == "v5_canonical":
            parsed, err, elapsed = run_canonical_triage(
                case["title"], case["body"], model=MODEL_NAME, ollama_url=OLLAMA_URL
            )
        else:
            # v2_baseline: direct canonical LLM call without pre-gate or post-gate
            payload = build_canonical_payload(case["title"], case["body"], model=MODEL_NAME)
            payload["options"]["temperature"] = 0.1
            parsed, err, elapsed = call_ollama(payload, ollama_url=OLLAMA_URL)

        total_time += elapsed
        ev = evaluate_canonical_case(case, parsed, err)

        exp_cat = CATEGORY_TO_CANONICAL.get(case["expected_category"], case["expected_category"])
        exp_pri = PRIORITY_TO_CANONICAL.get(case["expected_priority"], case["expected_priority"])
        got_cat = parsed.get("category", "ERROR") if isinstance(parsed, dict) else "ERROR"
        got_pri = parsed.get("priority", "ERROR") if isinstance(parsed, dict) else "ERROR"
        if not ev["category_ok"]:
            confusion[(exp_cat, got_cat)] += 1

        results.append(
            {
                "id": case["id"],
                "title": case["title"],
                "expected_category": exp_cat,
                "got_category": got_cat,
                "expected_priority": exp_pri,
                "got_priority": got_pri,
                "elapsed_sec": round(elapsed, 2),
                "eval": ev,
                "raw_output": parsed,
            }
        )

    n = len(results)
    avg_score = sum(r["eval"]["score"] for r in results) / n
    schema_rate = sum(r["eval"]["schema_ok"] for r in results) / n * 100
    cat_rate = sum(r["eval"]["category_ok"] for r in results) / n * 100
    pri_rate = sum(r["eval"]["priority_ok"] for r in results) / n * 100
    fmt_rate = sum(r["eval"]["format_ok"] for r in results) / n * 100
    ctx_rate = sum(r["eval"]["context_ok"] for r in results) / n * 100
    perfect = sum(1 for r in results if r["eval"]["score"] == 100)

    lines = [
        f"# 🧪 Local LLM Canonical Evaluation Report (`{MODEL_NAME}` | `{PROMPT_VERSION}`)",
        "",
        f"- **Dataset:** `{CASES_PATH}`",
        f"- **Weighted Accuracy Score:** **{avg_score:.1f}%**",
        f"- **Perfect Matches (100/100):** **{perfect}/{n}** ({perfect / n * 100:.1f}%)",
        f"- **Total / Average Time:** {total_time:.1f}s / {total_time / n:.1f}s",
        "",
        "## Metric Breakdown",
        "| Metric | Weight | Passed | Rate |",
        "| :--- | :---: | :---: | :---: |",
        f"| Canonical JSON Schema | 20 | {sum(r['eval']['schema_ok'] for r in results)}/{n} | {schema_rate:.1f}% |",
        f"| Category Match | 35 | {sum(r['eval']['category_ok'] for r in results)}/{n} | {cat_rate:.1f}% |",
        f"| Priority Match | 20 | {sum(r['eval']['priority_ok'] for r in results)}/{n} | {pri_rate:.1f}% |",
        f"| Length Constraints (<=3) | 10 | {sum(r['eval']['format_ok'] for r in results)}/{n} | {fmt_rate:.1f}% |",
        f"| Context Loyalty (Set-Diff) | 15 | {sum(r['eval']['context_ok'] for r in results)}/{n} | {ctx_rate:.1f}% |",
        "",
        "## Case Results",
        "| ID | Category (Exp → Got) | Priority (Exp → Got) | Score | Time | Notes |",
        "| :--- | :--- | :--- | :---: | :---: | :--- |",
    ]

    for r in results:
        ev = r["eval"]
        icon = "✅" if ev["score"] == 100 else ("⚠️" if ev["score"] >= 70 else "❌")
        notes_str = "; ".join(ev["notes"]) if ev["notes"] else "OK"
        lines.append(
            f"| {icon} {r['id']} | `{r['expected_category']}` → `{r['got_category']}` | "
            f"`{r['expected_priority']}` → `{r['got_priority']}` | **{ev['score']}** | {r['elapsed_sec']}s | {notes_str} |"
        )

    lines.append("")
    lines.append("## 🔍 Failure Summary")
    if confusion:
        for (exp, got), cnt in confusion.most_common():
            lines.append(f"- Expected `{exp}` but got `{got}`: **{cnt}x**")
    else:
        lines.append("- Zero category confusions.")

    report = "\n".join(lines) + "\n"
    with open("eval-report.md", "w", encoding="utf-8") as f:
        f.write(report)
    with open("eval-results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as f:
            f.write(report)

    print("\n" + report)


if __name__ == "__main__":
    main()
