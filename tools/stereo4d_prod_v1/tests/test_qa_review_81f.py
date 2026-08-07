from __future__ import annotations

import sys
import unittest
from pathlib import Path


MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))

from review_qa_81f import resolve_decision, validate_decisions  # noqa: E402


class QAReviewDecisionTests(unittest.TestCase):
    def test_unflagged_item_can_auto_accept_but_flagged_item_cannot(self):
        auto = resolve_decision("clip-a", [], "a" * 64, None)
        self.assertEqual(auto["decision"], "accept")
        self.assertEqual(auto["resolution_mode"], "automatic_technical_pass")
        with self.assertRaisesRegex(RuntimeError, "no explicit review decision"):
            resolve_decision("clip-b", ["possible_freeze"], "b" * 64, None)

    def test_explicit_decision_is_bound_to_the_exact_qa_receipt(self):
        decision = {
            "decision": "accept",
            "reviewer_id": "reviewer-1",
            "rationale": "visual stereo content confirmed",
            "qa_receipt_sha256": "a" * 64,
        }
        resolved = resolve_decision("clip-a", ["review"], "a" * 64, decision)
        self.assertEqual(resolved["resolution_mode"], "explicit_human_review")
        with self.assertRaisesRegex(RuntimeError, "different QA receipt"):
            resolve_decision("clip-a", ["review"], "b" * 64, decision)

    def test_decision_schema_rejects_duplicates_unknowns_and_empty_reason(self):
        valid = {
            "clip_id": "clip-a",
            "decision": "reject",
            "reviewer_id": "reviewer-1",
            "rationale": "vertical alignment is visibly invalid",
            "qa_receipt_sha256": "a" * 64,
        }
        parsed = validate_decisions([valid], {"clip-a"})
        self.assertEqual(parsed["clip-a"]["decision"], "reject")
        with self.assertRaises(RuntimeError):
            validate_decisions([valid, valid], {"clip-a"})
        with self.assertRaises(RuntimeError):
            validate_decisions([{**valid, "clip_id": "clip-b"}], {"clip-a"})
        with self.assertRaises(RuntimeError):
            validate_decisions([{**valid, "rationale": ""}], {"clip-a"})


if __name__ == "__main__":
    unittest.main()
