import json
import os
import unittest

from engine.triage_engine import (
    CANONICAL_SIGNALS,
    apply_canonical_post_processing,
    check_pre_lock,
    extract_present_signals,
    render_localized,
    render_markdown_comment,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestCanonicalTriageEngine(unittest.TestCase):
    def _load(self, rel_path):
        with open(os.path.join(REPO_ROOT, rel_path), "r", encoding="utf-8") as f:
            return json.load(f)

    def test_pre_gate_locks_all_vague_cases_and_never_locks_anchored_cases(self):
        for dataset in ("eval/cases.json", "eval/holdout_cases.json", "eval/cases_en.json"):
            for case in self._load(dataset):
                locked = check_pre_lock(case["title"], case["body"])
                if case["expected_category"] == "NEEDS_INFO":
                    self.assertIsNotNone(locked, f"Expected pre_gate lock for {case['id']}")
                    self.assertEqual(locked["category"], "NEEDS_INFO")
                    self.assertEqual(locked["priority"], "UNKNOWN")
                else:
                    self.assertIsNone(locked, f"Unexpected pre_gate lock for {case['id']}")

    def test_set_difference_removes_all_forbidden_signals(self):
        for dataset in ("eval/cases.json", "eval/holdout_cases.json", "eval/cases_en.json"):
            for case in self._load(dataset):
                if case["expected_category"] == "NEEDS_INFO":
                    continue
                # Simulate a worst-case LLM that asks for EVERY canonical signal
                simulated_llm = {
                    "summary": [case["title"]],
                    "missing_signals": list(CANONICAL_SIGNALS),
                    "category": case["expected_category"],
                    "priority": "HIGH",  # test priority calibration too
                }
                cleaned = apply_canonical_post_processing(case["title"], case["body"], simulated_llm)
                forbidden = set(case.get("forbidden_missing_signals") or [])
                overlap = forbidden.intersection(cleaned["missing_signals"])
                self.assertEqual(
                    overlap,
                    set(),
                    f"{case['id']} leaked forbidden signals {overlap}; detected={cleaned['detected_signals']}",
                )
                self.assertLessEqual(len(cleaned["missing_signals"]), 3)

    def test_boundary_calibration_fixes_adversarial_llm_mistakes(self):
        for dataset in ("eval/cases.json", "eval/holdout_cases.json", "eval/cases_en.json"):
            for case in self._load(dataset):
                if case["expected_category"] == "NEEDS_INFO":
                    continue
                # Simulate adversarial LLM misclassifications observed in real benchmarks:
                # e.g. TC-09 classified as FEATURE, TC-04/TC-06 as LOW, TC-03 as HIGH
                adversarial_cat = "FEATURE" if case["expected_category"] == "QUESTION" else case["expected_category"]
                adversarial_pri = "LOW" if case["expected_category"] == "FEATURE" else "HIGH"
                simulated = {
                    "summary": [case["title"]],
                    "missing_signals": ["REPRO_STEPS"],
                    "category": adversarial_cat,
                    "priority": adversarial_pri,
                }
                out = apply_canonical_post_processing(case["title"], case["body"], simulated)
                self.assertEqual(out["category"], case["expected_category"], f"Category mismatch on {case['id']}")
                self.assertEqual(out["priority"], case["expected_priority"], f"Priority mismatch on {case['id']}")

    def test_edge_localization_tr_and_en(self):
        sample = {
            "summary": ["Webhook returns 502."],
            "missing_signals": ["REPRO_STEPS", "LOGS"],
            "category": "BUG",
            "priority": "HIGH",
            "source": "local_hybrid",
        }
        tr = render_localized(sample, lang="tr")
        en = render_localized(sample, lang="en")
        self.assertEqual(tr["category_display"], "Hata (Bug)")
        self.assertEqual(en["category_display"], "Bug")
        self.assertEqual(tr["github_label"], "bug")
        self.assertIn("Otomatik Teknik Ön Analiz", render_markdown_comment(sample, "gemma3:4b", lang="tr"))
        self.assertIn("Automated Technical Triage", render_markdown_comment(sample, "gemma3:4b", lang="en"))


if __name__ == "__main__":
    unittest.main()
