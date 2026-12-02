"""Compute the frozen PA-MSP score from the three positive-class (UPA) scores."""

import argparse
import json
import math


WEIGHTS = {"clinical": 0.20, "radiomics": 0.40, "deep_learning": 0.40}
THRESHOLD = 0.37280027433815255


def _probability(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a numeric UPA score between 0 and 1")
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError(f"{name} must be a finite UPA score between 0 and 1")
    return number


def score_modalities(clinical, radiomics, deep_learning):
    scores = {"clinical": clinical, "radiomics": radiomics, "deep_learning": deep_learning}
    return sum(WEIGHTS[name] * _probability(scores[name], name) for name in WEIGHTS)


def predicted_subtype(score):
    return "UPA" if _probability(score, "PA-MSP") >= THRESHOLD else "BPA"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clinical", type=float, required=True)
    parser.add_argument("--radiomics", type=float, required=True)
    parser.add_argument("--dl", type=float, required=True, help="A510 UPA score")
    args = parser.parse_args()
    try:
        score = score_modalities(args.clinical, args.radiomics, args.dl)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps({"score_UPA": score, "fixed_threshold": THRESHOLD,
                      "threshold_class": predicted_subtype(score)}, allow_nan=False))


if __name__ == "__main__":
    main()
