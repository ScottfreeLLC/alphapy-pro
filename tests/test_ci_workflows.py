"""Check the GitHub Actions contracts without publishing or contacting providers."""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree

import pytest
import yaml

from scripts.check_test_report import MINIMUM_CASES, REQUIRED_CASES

ROOT = Path(__file__).resolve().parents[1]


def workflow(name):
    path = ROOT / ".github" / "workflows" / f"{name}.yml"
    return yaml.load(path.read_text(), Loader=yaml.BaseLoader)


def test_workflow_inputs_stay_literal_in_shell_steps():
    development = workflow("development")["jobs"]
    manual = workflow("manual-trigger")["jobs"]["trigger-workflows"]["steps"][0]
    validate = development["validate-branch"]["steps"][-1]
    changelog = development["check-changelog"]["steps"][-1]
    for step in (validate, changelog, manual):
        assert "${{" not in step["run"]

    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("Running the GitHub Actions shell steps requires Bash")

    def run(step, **env):
        return subprocess.run(
            [bash, "-eu", "-c", step["run"]],
            env={**os.environ, **env},
            capture_output=True,
            text=True,
        )

    assert run(validate, GITHUB_HEAD_REF="feature/new-model").returncode == 0
    branch = "hotfix/model-$USER"
    rejected = run(validate, GITHUB_HEAD_REF=branch)
    assert rejected.returncode != 0 and branch in rejected.stdout
    assert run(changelog, GITHUB_HEAD_REF=branch).returncode == 0
    message = 'Keep "$USER" and spaces'
    inputs = {
        "${{ inputs.message }}": message + "\nnext",
        "${{ inputs.workflow }}": "tests",
    }
    values = {key: inputs[value] for key, value in manual["env"].items()}
    output = run(manual, GITHUB_ACTOR="dev", GITHUB_REF_NAME=branch, **values)
    assert output.returncode == 0 and branch in output.stdout
    assert f"Message: {message} next" in output.stdout.splitlines()


def test_coverage_retry_can_download_the_report_for_seven_days():
    jobs = workflow("tests")["jobs"]
    upload = next(
        step["with"]
        for step in jobs["test"]["steps"]
        if step.get("uses", "").startswith("actions/upload-artifact@")
    )
    download = next(
        step["with"]
        for step in jobs["coverage"]["steps"]
        if step.get("uses", "").startswith("actions/download-artifact@")
    )
    assert int(upload["retention-days"]) >= 7
    assert upload["archive"] == "false"
    assert Path(upload["path"]).name == download["name"] == "coverage.xml"


def full_report():
    suite = ElementTree.Element("testsuite")
    for module, minimum in MINIMUM_CASES.items():
        required = sorted(REQUIRED_CASES.get(module, ()))
        for index in range(minimum - len(required)):
            ElementTree.SubElement(
                suite, "testcase", classname=f"{module}.Example", name=f"case{index}"
            )
        for name in required:
            ElementTree.SubElement(suite, "testcase", classname=module, name=name)
    return suite


def check(suite, tmp_path):
    report = tmp_path / "pytest.xml"
    ElementTree.ElementTree(suite).write(report)
    return subprocess.run(
        [sys.executable, ROOT / "scripts" / "check_test_report.py", report],
        capture_output=True,
        text=True,
    )


def test_junit_gate_runs_without_bash_or_python_on_path(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "")
    result = check(full_report(), tmp_path)
    assert result.returncode == 0, result.stderr


def test_junit_gate_rejects_a_replaced_learner_at_the_same_module_count(tmp_path):
    suite = full_report()
    case = next(t for t in suite if t.get("name").endswith("[tsfresh]"))
    case.set("name", "test_unrelated_behavior")
    result = check(suite, tmp_path)
    assert result.returncode != 0 and "[tsfresh]" in result.stderr


def test_junit_gate_rejects_missing_learner_tests_even_if_other_modules_grow(tmp_path):
    suite = full_report()
    assert check(suite, tmp_path).returncode == 0
    learner = [
        t for t in suite if t.get("classname").startswith("tests.test_kronos_features")
    ]
    for case in learner:
        case.set("classname", "tests.test_utilities")
        result = check(suite, tmp_path)
        assert result.returncode != 0 and "test_kronos_features" in result.stderr
    suite = full_report()
    ElementTree.SubElement(suite[0], "skipped")
    result = check(suite, tmp_path)
    assert result.returncode != 0 and "Unexpected skips" in result.stderr


def test_pypi_publish_requires_the_same_full_suite_as_pull_requests():
    release = workflow("release")
    assert release["on"] == {"push": {"tags": ["v*"]}}
    jobs = release["jobs"]
    assert {"build", "test"} <= set(jobs["publish"]["needs"])
    assert jobs["test"]["uses"] == "./.github/workflows/tests.yml"
    assert jobs["test"]["with"]["skip_coverage_upload"] == "true"
    tests = workflow("tests")
    flag = tests["on"]["workflow_call"]["inputs"]["skip_coverage_upload"]
    assert flag["type"] == "boolean" and flag["default"] == "false"
    suite = tests["jobs"]["test"]
    steps = suite["steps"]
    run_tests = next(s for s in steps if s.get("run", "").startswith("pytest tests/"))
    assert '--junitxml="$RUNNER_TEMP/pytest.xml"' in run_tests["run"]
    validate = next(
        s
        for s in steps
        if s.get("run")
        == 'python scripts/check_test_report.py "$RUNNER_TEMP/pytest.xml"'
    )
    assert steps.index(run_tests) < steps.index(validate)
    for required in (
        jobs["build"],
        jobs["test"],
        jobs["publish"],
        suite,
        run_tests,
        validate,
    ):
        assert "if" not in required
        assert "continue-on-error" not in required

    # Releases omit both transfers but still run pytest and validate its report.
    upload = next(
        s for s in steps if s.get("uses", "").startswith("actions/upload-artifact@")
    )
    for transfer in (upload, tests["jobs"]["coverage"]):
        assert transfer.get("if") == "inputs.skip_coverage_upload != true"
