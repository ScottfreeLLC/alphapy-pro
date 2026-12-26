"""Verify that the full AlphaPy suite ran, including optional learners."""

import sys
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree

# Keep reviewed minimums independent of the files present in the checkout.
# A deleted module must still be required, even if another module grows.
MINIMUM_CASES = {
    "tests.test_algos_catalog": 16,
    "tests.test_chart_cnn": 3,
    "tests.test_ci_workflows": 4,
    "tests.test_explain": 15,
    "tests.test_formula_search": 25,
    "tests.test_frame_types": 1,
    "tests.test_imports": 7,
    "tests.test_inference": 21,
    "tests.test_kronos_features": 3,
    "tests.test_learners": 7,
    "tests.test_metrics": 8,
    "tests.test_model_feature_selection": 3,
    "tests.test_networks": 12,
    "tests.test_pipeline_sequence": 2,
    "tests.test_plots": 3,
    "tests.test_registry_isolation": 2,
    "tests.test_saved_run": 3,
    "tests.test_sequence": 9,
    "tests.test_shuffle": 1,
    "tests.test_time_block_split": 3,
    "tests.test_ts2vec": 3,
    "tests.test_utilities": 11,
    "tests.test_version": 2,
}


def check_report(path: Path) -> None:
    report = ElementTree.parse(path)
    skipped = report.findall(".//skipped")
    if skipped:
        raise SystemExit(
            f"Unexpected skips: {len(skipped)}. See the pytest skip summary."
        )
    if report.findall(".//error") or report.findall(".//failure"):
        raise SystemExit("The test report contains failures or errors.")

    # Pytest appends the class name for methods in a test class.
    counts = Counter(
        ".".join(case.get("classname", "").split(".")[:2])
        for case in report.iter("testcase")
    )
    missing = [
        f"{module}: expected at least {minimum}, found {counts[module]}"
        for module, minimum in MINIMUM_CASES.items()
        if counts[module] < minimum
    ]
    if missing:
        raise SystemExit("Incomplete test suite:\n" + "\n".join(missing))


if __name__ == "__main__":
    check_report(Path(sys.argv[1]))
