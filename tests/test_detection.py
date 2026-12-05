import csv
from itertools import permutations
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.signal import butter, sosfiltfilt

from evaluate_detection import evaluate, match_marks
from run_detection import collect_candidates
import spectral_fusion


class RelativeTime:
    """Minimal UTC-like object for exercising CSV row creation with synthetic samples."""

    def __init__(self, value=0):
        self.value = value

    def __add__(self, seconds):
        return RelativeTime(self.value + seconds)

    def isoformat(self):
        return str(self.value)


def synthetic_signals():
    rate = 500
    time = np.arange(180 * rate) / rate
    rng = np.random.default_rng(0)
    signals = rng.normal(size=(3, len(time)))
    bands = [(11, 35), (38, 78), (13, 74), (49, 75), (5, 30)]
    for index, peak in enumerate(range(8, 174, 3)):
        sos = butter(4, bands[index % len(bands)], fs=rate, btype="bandpass", output="sos")
        wave = sosfiltfilt(sos, rng.normal(size=signals.shape), axis=-1)
        signals += (
            wave * rng.uniform(1, 9) * np.exp(-(((time - peak) / rng.uniform(0.18, 1.3)) ** 2))
        )
    return signals, rate


class DetectionTests(unittest.TestCase):
    def test_candidate_history_and_object2d_switch(self):
        signals, rate = synthetic_signals()
        full = spectral_fusion.analyze(signals, rate)
        detections, candidates, checks = collect_candidates(full, RelativeTime())
        self.assertTrue(any(row["fusion_stage"] == "object2d" for row in full["added"]))

        expected_ids = {row["candidate_id"] for row in detections}
        self.assertEqual(len(expected_ids), len(detections))
        self.assertEqual(len({row["candidate_id"] for row in candidates}), len(candidates))
        actual_ids = {
            row["candidate_id"] for row in candidates if row["final_status"] == "accepted"
        }
        self.assertEqual(expected_ids, actual_ids)
        seen = {}
        for row in checks:
            seen.setdefault(row["candidate_id"], []).append(row)
        histories = [
            seen[row["candidate_id"]]
            for row in candidates
            if row["final_status"] == "rejected" and row["final_reason"].startswith("hf_")
        ]
        self.assertTrue(
            any(
                rows[0]["reason"] == "ok" and rows[-1]["check_stage"] == "hf_review"
                for rows in histories
            )
        )

        with patch.object(
            spectral_fusion,
            "spectral_object2d_review",
            side_effect=AssertionError("Object2D was called"),
        ):
            ablation = spectral_fusion.analyze(signals, rate, object2d=False)
        self.assertEqual(ablation["original"], full["original"])
        self.assertFalse(any(row["fusion_stage"] == "object2d" for row in ablation["checked"]))


class EvaluationTests(unittest.TestCase):
    def test_matching_against_exhaustive_search(self):
        rng = np.random.default_rng(7)
        for _ in range(100):
            reference = sorted(int(x) for x in rng.integers(0, 12, size=rng.integers(1, 5)))
            detected = sorted(int(x) for x in rng.integers(0, 12, size=rng.integers(1, 5)))
            tolerance = int(rng.integers(1, 6))
            pairings = permutations(range(len(detected) + len(reference)), len(reference))
            optimum = (0, 0)
            for pairing in pairings:
                errors = [
                    abs(reference[i] - detected[j])
                    for i, j in enumerate(pairing)
                    if j < len(detected)
                ]
                if all(error <= tolerance for error in errors):
                    optimum = min(optimum, (-len(errors), sum(errors)))
            pairs = match_marks(reference, detected, tolerance)
            self.assertEqual(
                (-len(pairs), sum(abs(reference[i] - detected[j]) for i, j in pairs)), optimum
            )

    def test_window_branch_credit_and_random_shift(self):
        def stamp(seconds):
            minutes, seconds = divmod(seconds, 60)
            return f"2023-03-07T16:{minutes:02d}:{seconds:02d}Z"

        def save(path, columns, rows):
            with path.open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(columns)
                writer.writerows(rows)

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            baseline = [
                [stamp(12), "v5", ""],
                [stamp(21), "v5", ""],
                [stamp(90), "v5", ""],
                [stamp(100), "v5", ""],
            ]
            all_detections = baseline + [
                [stamp(20), "fusion", "v2"],
                [stamp(29), "fusion", "object2d"],
            ]
            header = ("peak_utc", "detector", "fusion_stage")
            save(path / "v5.csv", header, baseline)
            save(path / "fusion.csv", header, all_detections)
            save(path / "ablation.csv", header, all_detections[:-1])
            save(
                path / "reference.csv",
                ("station", "peak_utc"),
                [("S30", stamp(20)), ("S30", stamp(100))],
            )
            columns = (
                "window",
                "station",
                "start_utc",
                "end_utc",
                "complete_reference",
                "v5_csv",
                "fusion_csv",
                "fusion_no_object2d_csv",
            )
            row = [
                "day",
                "S30",
                stamp(0),
                stamp(100),
                "true",
                "v5.csv",
                "fusion.csv",
                "ablation.csv",
            ]
            save(path / "manifest.csv", columns, [row])
            summary, _, branches, _ = evaluate(path / "manifest.csv", path / "reference.csv")
            v5 = next(x for x in summary if x["mode"] == "v5" and x["tolerance_s"] == 1)
            joint_v5 = next(
                x
                for x in branches
                if x["mode"] == "fusion" and x["branch"] == "v5" and x["tolerance_s"] == 1
            )
            self.assertEqual((v5["matched"], v5["reference"], v5["detections"]), (1, 1, 3))
            self.assertEqual(v5["random_matches"], 1 / 6)  # +30 s wraps 90 s to 20 s.
            self.assertEqual(joint_v5["matched"], 0)
            row[4] = "false"
            save(path / "manifest.csv", columns, [row])
            summary, _, branches, _ = evaluate(path / "manifest.csv", path / "reference.csv")
            self.assertTrue(all(x["precision"] is None for x in summary + branches))


if __name__ == "__main__":
    unittest.main()
