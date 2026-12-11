import unittest
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from triage import DESKS, audit, evaluate, load_complaints
from run_llm import map_answer
from make_eval40 import learner_seed, main as make_eval40


class TriageTests(unittest.TestCase):
    def test_eval40_seed_normalizes_learner_id(self):
        self.assertEqual(learner_seed(" C4-017 "), learner_seed("c4-017"))
        self.assertNotEqual(learner_seed("c4-017"), learner_seed("c4-018"))

    def test_eval40_matches_course_sampling_order(self):
        frame = pd.DataFrame(
            [{"desk": desk, "narrative": str(index), "row_id": index}
             for index, desk in enumerate(desk for desk in DESKS for _ in range(7))]
        )
        expected = [
            45, 19, 13, 53, 30, 34, 54, 27, 51, 18, 50, 43, 29, 9, 11, 21, 20, 8, 33, 2,
            17, 48, 46, 38, 32, 35, 49, 1, 23, 22, 24, 40, 6, 3, 10, 16, 37, 39, 44, 4,
        ]
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / "data"
            data.mkdir()
            frame.to_csv(data / "eval_pool.csv", index=False)
            original_dir = os.getcwd()
            try:
                os.chdir(directory)
                with patch.dict(os.environ, {"LEARNER_ID": "c4-017"}):
                    make_eval40()
                self.assertEqual(pd.read_csv(data / "eval40.csv")["row_id"].tolist(), expected)
            finally:
                os.chdir(original_dir)

    def test_audit_counts_all_rows_in_repeated_openings(self):
        frame = pd.DataFrame(
            {
                "narrative": ["same opening" + "a" * 60 + "first", "same opening" + "a" * 60 + "second", "unique"],
                "desk": [DESKS[0], DESKS[1], DESKS[0]],
            }
        )
        result = audit(frame)
        self.assertEqual(result["rows_with_repeated_first_60"], 2)
        self.assertEqual(result["majority_accuracy"], 2 / 3)

    def test_label_mapping_accepts_only_full_label_after_trim(self):
        self.assertEqual(map_answer("  credit reporting\n"), "Credit reporting")
        self.assertIsNone(map_answer("The correct desk is Credit reporting"))
        self.assertIsNone(map_answer("Credit reporting."))

    def test_unparseable_prediction_counts_as_wrong(self):
        result = evaluate(["Credit reporting"], ["__UNPARSEABLE__"])
        self.assertEqual(result["accuracy"], 0)
        self.assertEqual(result["misroutes_per_1000"], 1000)

    def test_loader_rejects_unknown_labels(self):
        frame = pd.DataFrame({"narrative": ["complaint"], "desk": ["Unknown desk"]})
        with self.assertRaisesRegex(ValueError, "Unknown desk labels"):
            load_complaints_from_frame(frame)


def load_complaints_from_frame(frame):
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "data.csv"
        frame.to_csv(path, index=False)
        return load_complaints(path)


if __name__ == "__main__":
    unittest.main()
