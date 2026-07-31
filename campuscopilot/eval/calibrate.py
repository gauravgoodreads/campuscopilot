"""Calibrate the abstain threshold from data.

The threshold is chosen on a calibration split only, then applied unchanged to
a disjoint test split, so the reported abstention accuracy is not the same
number the threshold was fitted on.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CalibrationResult:
    threshold: float
    calibration_balanced_accuracy: float
    n_in_scope: int
    n_out_of_scope: int
    sweep: list[dict[str, float]]

    def as_dict(self) -> dict:
        return {
            "threshold": round(self.threshold, 4),
            "calibration_balanced_accuracy": round(self.calibration_balanced_accuracy, 4),
            "n_in_scope_calibration": self.n_in_scope,
            "n_out_of_scope_calibration": self.n_out_of_scope,
            "objective": "balanced accuracy (answer in-scope vs abstain out-of-scope)",
            "sweep": self.sweep,
        }


def calibrate_threshold(
    in_scope_scores: list[float],
    out_of_scope_scores: list[float],
    lo: float = 0.05,
    hi: float = 0.95,
    step: float = 0.01,
) -> CalibrationResult:
    """Pick the threshold maximising balanced accuracy on the calibration split.

    A question is answered when confidence >= threshold. The two class
    accuracies are weighted equally so an imbalanced split cannot be gamed by
    always answering or always abstaining.
    """
    if not in_scope_scores or not out_of_scope_scores:
        raise ValueError("both in-scope and out-of-scope calibration scores are required")

    sweep: list[dict[str, float]] = []
    best_threshold, best_score = lo, -1.0

    steps = int(round((hi - lo) / step)) + 1
    for i in range(steps):
        threshold = round(lo + i * step, 4)
        true_answer = sum(1 for s in in_scope_scores if s >= threshold) / len(in_scope_scores)
        true_abstain = sum(
            1 for s in out_of_scope_scores if s < threshold
        ) / len(out_of_scope_scores)
        balanced = (true_answer + true_abstain) / 2.0
        sweep.append(
            {
                "threshold": threshold,
                "in_scope_answer_rate": round(true_answer, 4),
                "out_of_scope_abstain_rate": round(true_abstain, 4),
                "balanced_accuracy": round(balanced, 4),
            }
        )
        if balanced > best_score:
            best_score, best_threshold = balanced, threshold

    return CalibrationResult(
        threshold=best_threshold,
        calibration_balanced_accuracy=best_score,
        n_in_scope=len(in_scope_scores),
        n_out_of_scope=len(out_of_scope_scores),
        sweep=sweep,
    )
