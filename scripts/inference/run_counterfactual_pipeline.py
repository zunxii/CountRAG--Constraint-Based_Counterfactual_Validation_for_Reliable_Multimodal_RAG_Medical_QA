"""Run the calibrated concept predictor with optional generation for accepted results."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.inference.run_counterfactuals import main


if __name__ == "__main__":
    main(explain=True)
