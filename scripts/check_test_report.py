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
    "tests.test_ci_workflows": 6,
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

# Keep one real learning check for each optional model, even when another
# case is added to the same module. Parameter IDs are the model names.
REQUIRED_CASES = {
    "tests.test_learners": {
        f"test_each_learner_finds_a_pattern_visible_only_in_the_window_shape[{learner}]"
        for learner in ("minirocket", "tsfresh", "symbolic")
    },
    "tests.test_networks": {
        f"test_each_network_learns_a_pattern_visible_only_in_the_window_shape[{arch}]"
        for arch in ("cnn", "lstm", "gru", "inception", "tcn", "patch", "cnn_lstm")
    },
    "tests.test_chart_cnn": {"test_the_cnn_learns_a_shape_from_the_images"},
    "tests.test_formula_search": {"test_planted_relationship_is_found"},
    "tests.test_kronos_features": {"test_frozen_features_expose_a_planted_shape"},
    "tests.test_ts2vec": {
        "test_label_free_features_expose_the_shape_and_each_row_is_encoded_on_its_own"
    },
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
    counts: Counter[str] = Counter()
    observed = set()
    for case in report.iter("testcase"):
        classname = case.get("classname", "")
        counts[".".join(classname.split(".")[:2])] += 1
        observed.add((classname, case.get("name", "")))
    missing = [
        f"{module}: expected at least {minimum}, found {counts[module]}"
        for module, minimum in MINIMUM_CASES.items()
        if counts[module] < minimum
    ]
    missing.extend(
        f"{module}::{name} did not run"
        for module, names in REQUIRED_CASES.items()
        for name in sorted(names)
        if (module, name) not in observed
    )
    if missing:
        raise SystemExit("Incomplete test suite:\n" + "\n".join(missing))


if __name__ == "__main__":
    check_report(Path(sys.argv[1]))
