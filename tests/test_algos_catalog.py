"""Every scikit-learn setting in config/algos.yml exists on its estimator. A setting scikit-learn has removed
otherwise fails only when that algorithm is trained or searched."""

from pathlib import Path

import pytest

from alphapy.estimators import estimator_map, get_algos_config

SPECS = get_algos_config(str(Path(__file__).parents[1] / "config"))
SKLEARN = [
    a
    for a in SPECS
    if a in estimator_map and estimator_map[a].__module__.startswith("sklearn.")
]


@pytest.mark.parametrize("algo", SKLEARN)
def test_catalog_settings_exist_on_the_estimator(algo):
    known = set(estimator_map[algo]().get_params())
    unknown = (set(SPECS[algo]["params"]) | set(SPECS[algo]["grid"])) - known
    assert (
        not unknown
    ), f"{algo} has settings scikit-learn does not accept: {sorted(unknown)}"
