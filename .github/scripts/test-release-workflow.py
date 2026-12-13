#!/usr/bin/env python3
"""Exercise release decisions with local stubs for Git and the registries."""

from contextlib import redirect_stdout
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib import request

import yaml

ROOT = Path(__file__).resolve().parents[2]

STUBS = """
git() {
  [[ "$*" == "ls-remote --exit-code --tags origin refs/tags/$TAG" ]] || return 99
  return "$TAG_STATUS"
}
python() {
  if [[ "$#" == 1 ]]; then
    command python3 "$@"
  else
    cat >/dev/null
    echo "$REGISTRY_STATUS"
  fi
}
gh() {
  if [[ "$*" == "api --include repos/$GITHUB_REPOSITORY/releases/tags/$TAG" ]]; then
    echo "HTTP/2.0 $RELEASE_STATUS stub"
    [[ "$RELEASE_STATUS" == 200 ]]
  elif [[ "$*" == "release create $TAG --verify-tag --title $TAG --notes Release $TAG --prerelease=$PRERELEASE" ]]; then
    touch "$RUNNER_TEMP/create-attempted"
    [[ "$TAG_STATUS" == 0 ]] || return 1
    touch "$RUNNER_TEMP/release-created"
  else
    return 99
  fi
}
"""


class ReleaseWorkflowTests(unittest.TestCase):
    def setUp(self):
        jobs = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text())["jobs"]
        self.plan = next(step["run"] for step in jobs["plan"]["steps"] if step.get("id") == "plan")
        self.release = next(step["run"] for step in jobs["github_release"]["steps"] if "run" in step)

    def run_step(self, step, workdir, *, tag, registry=200, release=200, version="1.2.3", prerelease=False):
        (workdir / "pyproject.toml").write_text(f'[project]\nversion = "{version}"\n')
        env = {
            **os.environ,
            "GITHUB_OUTPUT": str(workdir / "output"),
            "GITHUB_REPOSITORY": "example/sdk",
            "RUNNER_TEMP": str(workdir),
            "TAG": f"v{version}",
            "PRERELEASE": str(prerelease).lower(),
            "TAG_STATUS": str(tag),
            "REGISTRY_STATUS": str(registry),
            "RELEASE_STATUS": str(release),
        }
        return subprocess.run(
            ["bash", "-c", STUBS + step], cwd=workdir, env=env,
            text=True, capture_output=True, check=False,
        )

    def test_plan_distinguishes_missing_versions_from_lookup_failures(self):
        cases = [
            (0, 200, 0, "false", "true"),
            (2, 404, 0, "true", "false"),
            (0, 404, 1, None, None),
            (2, 200, 1, None, None),
            (128, 404, 128, None, None),
            (2, 503, 1, None, None),
        ]
        for tag, registry, exit_code, should_release, reconcile in cases:
            with self.subTest(tag=tag, registry=registry), tempfile.TemporaryDirectory() as temp:
                output = Path(temp) / "output"
                result = self.run_step(self.plan, Path(temp), tag=tag, registry=registry)
                self.assertEqual(result.returncode, exit_code, result.stdout + result.stderr)
                if exit_code:
                    self.assertFalse(output.exists())
                    continue
                self.assertEqual(dict(line.split("=", 1) for line in output.read_text().splitlines()), {
                    "should_release": should_release,
                    "reconcile_release": reconcile,
                    "version": "1.2.3",
                    "tag": "v1.2.3",
                    "prerelease": "false",
                })

    def test_package_gate_requires_notes_for_the_candidate(self):
        gate = runpy.run_path(str(ROOT / ".github/scripts/check-package-version.py"))
        require_notes = gate["require_release_notes"]
        version = gate["Version"]("1.0.10rc1")
        require_notes("## 1.0.10-rc1\n\n- Fix the client.\n", version)
        previous = "## 1.0.9\n\n- Older notes.\n"
        for text in (previous, "## 1.0.10rc1\n\n" + previous):
            with self.assertRaisesRegex(SystemExit, "Add release notes"):
                require_notes(text, version)

    def test_local_versions_are_rejected_before_publication(self):
        with tempfile.TemporaryDirectory() as temp:
            result = self.run_step(self.plan, Path(temp), tag=2, registry=404, version="1.0.10+build.1")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("PyPI does not accept local versions", result.stderr)
            self.assertFalse((Path(temp) / "output").exists())

    def test_plan_and_release_preserve_prerelease_tag_spellings(self):
        for version in ("1.2.3_rc1", "1.2.3-rc1", "1.2.3rc1", "1.2.3.dev1"):
            with self.subTest(version=version), tempfile.TemporaryDirectory() as temp:
                workdir = Path(temp)
                plan = self.run_step(self.plan, workdir, tag=0, version=version)
                self.assertEqual(plan.returncode, 0, plan.stdout + plan.stderr)
                outputs = dict(line.split("=", 1) for line in (workdir / "output").read_text().splitlines())
                self.assertEqual(outputs["reconcile_release"], "true")
                self.assertEqual(outputs["tag"], f"v{version}")
                self.assertEqual(outputs["prerelease"], "true")
                release = self.run_step(
                    self.release, workdir, tag=0, release=404, version=version, prerelease=True
                )
                self.assertEqual(release.returncode, 0, release.stdout + release.stderr)
                self.assertTrue((workdir / "release-created").exists())

    def test_pypi_reconciliation_requires_both_available_distributions(self):
        _, present, source = self.plan.partition("status=\"$(python - \"$version\" <<'PY'\n")
        self.assertTrue(present)
        script, terminator, _ = source.partition("\nPY\n")
        self.assertTrue(terminator)
        wheel = {"filename": "silmaril_security_sdk-1.2.3-py3-none-any.whl"}
        sdist = {"filename": "silmaril_security_sdk-1.2.3.tar.gz"}
        cases = [
            ([wheel, sdist], None),
            ([wheel], sdist),
            ([sdist], wheel),
            ([wheel, sdist | {"yanked": True}], sdist),
            ([wheel | {"yanked": True}, sdist], wheel),
        ]
        for urls, missing in cases:
            with self.subTest(urls=urls), redirect_stdout(StringIO()) as output:
                response = BytesIO(json.dumps({"urls": urls}).encode())
                response.status = 200
                with (
                    patch.object(sys, "argv", ["-", "1.2.3"]),
                    patch.object(request, "urlopen", return_value=response),
                ):
                    if missing:
                        with self.assertRaises(SystemExit) as failure:
                            exec(script, {})
                        self.assertIn(missing["filename"], str(failure.exception))
                        self.assertEqual(output.getvalue(), "")
                    else:
                        exec(script, {})
                        self.assertEqual(output.getvalue(), "200\n")

    def test_pypi_reconciliation_uses_canonical_prerelease_filenames(self):
        script = self.plan.split("status=\"$(python - \"$version\" <<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
        canonical = "1.2.3rc1"
        urls = [
            {"filename": f"silmaril_security_sdk-{canonical}-py3-none-any.whl"},
            {"filename": f"silmaril_security_sdk-{canonical}.tar.gz"},
        ]
        response = BytesIO(json.dumps({"urls": urls}).encode())
        response.status = 200
        with (
            patch.object(sys, "argv", ["-", "1.2.3-rc1"]),
            patch.object(request, "urlopen", return_value=response) as urlopen,
            redirect_stdout(StringIO()) as output,
        ):
            exec(script, {})
        urlopen.assert_called_once_with(
            f"https://pypi.org/pypi/silmaril-security-sdk/{canonical}/json", timeout=20
        )
        self.assertEqual(output.getvalue(), "200\n")

    def test_release_is_created_only_for_missing_metadata_and_an_existing_tag(self):
        for status, tag, exit_code, attempted, created in [
            (200, 0, 0, False, False),
            (404, 0, 0, True, True),
            (404, 2, 1, True, False),
            (403, 0, 1, False, False),
            (500, 0, 1, False, False),
        ]:
            with self.subTest(status=status, tag=tag), tempfile.TemporaryDirectory() as temp:
                workdir = Path(temp)
                result = self.run_step(self.release, workdir, tag=tag, release=status)
                self.assertEqual(result.returncode, exit_code, result.stdout + result.stderr)
                self.assertEqual((workdir / "create-attempted").exists(), attempted)
                self.assertEqual((workdir / "release-created").exists(), created)
                if status in (403, 500):
                    self.assertIn(f"HTTP/2.0 {status}", result.stderr)


if __name__ == "__main__":
    unittest.main()
