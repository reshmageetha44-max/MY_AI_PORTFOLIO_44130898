"""Offline tests: no API key, no internet, no Streamlit needed.

Run:  python -m unittest discover -s tests -v
These test the Python validation rules (AI Rule, section 04). Live-model tests
are recorded separately in test-log.md.
"""
import io
import json
import random
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mcq_utils as m  # noqa: E402

GOOD = {
    "question": "Which protocol is connection-oriented and reliable?",
    "options": ["TCP", "UDP", "ARP", "ICMP"],
    "correct_answer": "TCP",
    "explanation": "TCP sets up a connection and guarantees ordered, reliable delivery.",
}


def mcq(**changes):
    d = json.loads(json.dumps(GOOD))
    d.update(changes)
    return d


class DatasetTests(unittest.TestCase):
    def test_01_sample_dataset_is_valid_and_large_enough(self):
        df, warns = m.validate_dataframe(m.load_csv(m.BASE_DIR / "data" / "topic_facts.csv"))
        self.assertGreaterEqual(len(df), 100)
        self.assertEqual(warns, [])
        self.assertGreaterEqual(df["subject"].nunique(), 7)

    def test_02_empty_file_rejected(self):
        with self.assertRaises(m.DatasetError):
            m.load_csv(io.StringIO(""))

    def test_03_header_only_file_rejected(self):
        df = m.load_csv(io.StringIO("fact_id,subject,topic,fact,difficulty\n"))
        with self.assertRaises(m.DatasetError):
            m.validate_dataframe(df)

    def test_04_missing_column_named_in_error(self):
        df = m.load_csv(io.StringIO("fact_id,subject,topic,fact\n1,DBMS,Keys,A primary key is unique\n"))
        with self.assertRaises(m.DatasetError) as ctx:
            m.validate_dataframe(df)
        self.assertIn("difficulty", str(ctx.exception))

    def test_05_bad_rows_removed_with_warnings(self):
        csv = ("fact_id,subject,topic,fact,difficulty\n"
               "1,DBMS,Keys,A primary key uniquely identifies a row,easy\n"
               "1,DBMS,Keys,Duplicate id row here for test,Easy\n"
               "2,DBMS,Keys,,Easy\n"
               "3,DBMS,Keys,Fact with an invalid difficulty value,Extreme\n")
        df, warns = m.validate_dataframe(m.load_csv(io.StringIO(csv)))
        self.assertEqual(len(df), 1)
        self.assertEqual(df.loc[0, "difficulty"], "Easy")  # normalised
        self.assertEqual(len(warns), 3)

    def test_06_filter_with_pandas(self):
        df, _ = m.validate_dataframe(m.load_csv(m.BASE_DIR / "data" / "topic_facts.csv"))
        out = m.filter_facts(df, ["DBMS"], None, ["Hard"])
        self.assertTrue((out["subject"] == "DBMS").all() and (out["difficulty"] == "Hard").all())
        self.assertEqual(len(out), 3)
        self.assertEqual(len(m.filter_facts(df, ["DBMS"], ["No Such Topic"], None)), 0)


class MCQRuleTests(unittest.TestCase):
    def test_07_valid_mcq_accepted(self):
        out = m.validate_mcq(mcq())
        self.assertEqual(out["options"][out["correct_index"]], "TCP")

    def test_08_duplicate_options_rejected(self):
        with self.assertRaisesRegex(m.MCQRejected, "Duplicate"):
            m.validate_mcq(mcq(options=["TCP", "UDP", "udp.", "ICMP"]))

    def test_09_missing_answer_rejected(self):
        bad = mcq()
        del bad["correct_answer"]
        with self.assertRaisesRegex(m.MCQRejected, "Missing field"):
            m.validate_mcq(bad)

    def test_10_answer_not_in_options_rejected(self):
        with self.assertRaisesRegex(m.MCQRejected, "does not match"):
            m.validate_mcq(mcq(correct_answer="HTTP"))

    def test_11_wrong_option_count_rejected(self):
        for opts in (["TCP", "UDP", "ARP"], ["TCP", "UDP", "ARP", "ICMP", "IP"]):
            with self.assertRaisesRegex(m.MCQRejected, "exactly 4"):
                m.validate_mcq(mcq(options=opts))

    def test_12_all_of_the_above_rejected(self):
        with self.assertRaisesRegex(m.MCQRejected, "above"):
            m.validate_mcq(mcq(options=["TCP", "UDP", "ARP", "All of the above"]))

    def test_13_model_error_reply_rejected(self):
        with self.assertRaisesRegex(m.MCQRejected, "declined"):
            m.validate_mcq({"error": "fact too short"})

    def test_14_letter_answer_accepted(self):
        out = m.validate_mcq(mcq(correct_answer="b"))
        self.assertEqual(out["correct_index"], 1)

    def test_15_multiline_explanation_flattened_long_one_rejected(self):
        self.assertNotIn("\n", m.validate_mcq(mcq(explanation="Line one is here.\nLine two is here."))["explanation"])
        with self.assertRaisesRegex(m.MCQRejected, "longer than one line"):
            m.validate_mcq(mcq(explanation="word " * 80))

    def test_16_json_extraction(self):
        self.assertEqual(m.extract_json('```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(m.extract_json('Sure! {"a": 1} hope it helps'), {"a": 1})
        for bad in ("", "not json at all", "{broken"):
            with self.assertRaises(ValueError):
                m.extract_json(bad)

    def test_17_shuffle_keeps_correct_answer(self):
        base = m.validate_mcq(mcq())
        for seed in range(20):
            out = m.shuffle_options(base, random.Random(seed))
            self.assertEqual(sorted(out["options"]), sorted(base["options"]))
            self.assertEqual(out["options"][out["correct_index"]], "TCP")


class PipelineTests(unittest.TestCase):
    """generate_quiz with a fake LLM, to test rejection tracking end to end."""

    def setUp(self):
        self.original = m.call_llm
        self.facts = pd.DataFrame([
            {"fact_id": "T1", "subject": "CN", "topic": "P", "fact": "TCP is connection oriented and reliable.", "difficulty": "Easy"},
            {"fact_id": "T2", "subject": "CN", "topic": "P", "fact": "TCP is reliable.", "difficulty": "Easy"},  # too short
            {"fact_id": "T3", "subject": "CN", "topic": "P", "fact": "UDP is connectionless and unreliable protocol.", "difficulty": "Easy"},
        ])

    def tearDown(self):
        m.call_llm = self.original

    def test_18_rejections_retries_and_skips_are_tracked(self):
        replies = iter([
            json.dumps(mcq(options=["TCP", "TCP", "ARP", "ICMP"])),  # T1 attempt 1: duplicate -> rejected
            json.dumps(mcq()),                                        # T1 attempt 2: ok
            "this is not json",                                       # T3 attempt 1: invalid
            "{broken",                                                # T3 attempt 2: invalid -> fact fails
        ])
        m.call_llm = lambda *a, **k: next(replies)
        res = m.generate_quiz(self.facts, client=None, verify=False, max_attempts=2, seed=1)
        self.assertEqual(len(res["questions"]), 1)
        self.assertEqual(res["failed_ids"], ["T3"])
        self.assertEqual(len(res["skipped"]), 1)
        summary = m.rejection_summary(res["attempts"])
        self.assertEqual((summary["attempts"], summary["accepted"], summary["rejected"]), (4, 1, 3))
        self.assertAlmostEqual(summary["rejection_rate"], 75.0)

    def test_19_verifier_rejects_unsupported_answer(self):
        replies = iter([json.dumps(mcq()),
                        json.dumps({"correct_option_supported": False, "other_options_also_correct": False, "reason": "no"})])
        m.call_llm = lambda *a, **k: next(replies)
        res = m.generate_quiz(self.facts.iloc[[0]], client=None, verify=True, max_attempts=1)
        self.assertEqual(res["questions"], [])
        self.assertIn("does not support", res["attempts"].loc[0, "reason"])

    def test_20_fatal_api_error_stops_run_cleanly(self):
        def boom(*a, **k):
            raise m.FatalAPIError("Invalid Groq API key.")
        m.call_llm = boom
        res = m.generate_quiz(self.facts, client=None, verify=False)
        self.assertEqual(res["fatal"], "Invalid Groq API key.")
        self.assertEqual(res["questions"], [])

    def test_21_export_columns(self):
        res_q = m.shuffle_options(m.validate_mcq(mcq()), random.Random(0))
        res_q.update(fact_id="T1", subject="CN", topic="P", difficulty="Easy", source_fact="x")
        out = m.questions_to_dataframe([res_q])
        self.assertEqual(list(out.columns)[:5], ["fact_id", "subject", "topic", "difficulty", "question"])
        self.assertIn(out.loc[0, "correct_answer"], m.LETTERS)

    def test_22_prompt_sends_only_needed_columns(self):
        msgs = m.build_messages(self.facts.iloc[0], "v2")
        text = msgs[1]["content"]
        self.assertIn("TCP is connection oriented", text)
        self.assertNotIn("T1", text)  # fact_id is not sent
        self.assertNotIn("{fact}", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
