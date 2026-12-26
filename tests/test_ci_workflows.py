"""Check the GitHub Actions contracts without publishing or contacting providers."""

import os
import subprocess
from pathlib import Path
from xml.etree import ElementTree

import yaml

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

    def run(step, **env):
        return subprocess.run(
            ["bash", "-eu", "-c", step["run"]],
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


def test_junit_gate_rejects_missing_learner_tests_even_if_other_modules_grow(tmp_path):
    steps = workflow("tests")["jobs"]["test"]["steps"]
    command = next(
        step["run"] for step in steps if "check_test_report.py" in step.get("run", "")
    )
    suite = ElementTree.Element("testsuite")
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        count = 3 if path.stem == "test_kronos_features" else 30
        for index in range(count):
            ElementTree.SubElement(
                suite,
                "testcase",
                classname=f"tests.{path.stem}.Example",
                name=f"case{index}",
            )

    def check():
        ElementTree.ElementTree(suite).write(tmp_path / "pytest.xml")
        return subprocess.run(
            ["bash", "-eu", "-c", command],
            cwd=ROOT,
            env={**os.environ, "RUNNER_TEMP": str(tmp_path)},
            capture_output=True,
            text=True,
        )

    assert check().returncode == 0
    learner = suite.findall(
        "./testcase[@classname='tests.test_kronos_features.Example']"
    )
    for case in learner:
        case.set("classname", "tests.test_utilities")
        result = check()
        assert result.returncode != 0 and "test_kronos_features" in result.stderr
    for case in learner:
        case.set("classname", "tests.test_kronos_features.Example")
    ElementTree.SubElement(learner[0], "skipped")
    result = check()
    assert result.returncode != 0 and "Unexpected skips" in result.stderr


def test_pypi_publish_requires_the_same_full_suite_as_pull_requests():
    release = workflow("release")
    assert release["on"] == {"push": {"tags": ["v*"]}}
    jobs = release["jobs"]
    assert {"build", "test"} <= set(jobs["publish"]["needs"])
    assert "if" not in jobs["publish"]
    assert jobs["test"]["uses"] == "./.github/workflows/tests.yml"
    assert jobs["test"]["with"]["skip_coverage_upload"] == "true"
    tests = workflow("tests")
    assert "workflow_call" in tests["on"]
    suite = tests["jobs"]["test"]
    assert "if" not in suite
    commands = [step["run"] for step in suite["steps"] if "run" in step]
    assert any("pytest tests/" in command for command in commands)
    assert any("check_test_report.py" in command for command in commands)
