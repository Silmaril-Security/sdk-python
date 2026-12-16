"""Require a release version increase for changes to package inputs."""

import subprocess
import sys
import tomllib

from packaging.version import InvalidVersion, Version


MANIFEST = "pyproject.toml"
PACKAGE_INPUTS = (
    "src",
    "pyproject.toml",
    "README.md",
    "CHANGELOG.md",
    "LICENSE",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "hatch_build.py",
)


def version_at(revision):
    manifest = subprocess.check_output(
        ["git", "show", f"{revision}:{MANIFEST}"], text=True
    )
    value = tomllib.loads(manifest)["project"]["version"]
    parsed = Version(value)
    if parsed.local is not None:
        raise SystemExit("PyPI does not accept local versions")
    return parsed


def require_release_notes(changelog, version):
    # Compare PEP 440 versions so the source tag spelling can be preserved.
    for section in ("\n" + changelog).split("\n## ")[1:]:
        heading, _, notes = section.partition("\n")
        try:
            documented = Version(heading.strip())
        except InvalidVersion:
            continue
        if documented == version and notes.strip():
            return
    raise SystemExit(f"Add release notes under '## {version}' in CHANGELOG.md")


def main(base, candidate):
    diff = subprocess.run(
        ["git", "diff", "--quiet", "--no-renames", base, candidate, "--", *PACKAGE_INPUTS]
    )
    if diff.returncode == 0:
        print("Package inputs are unchanged.")
        return
    if diff.returncode != 1:
        diff.check_returncode()
    proposed = version_at(candidate)
    if proposed <= version_at(base):
        raise SystemExit(f"Package inputs changed. Increase the version in {MANIFEST} in this PR.")
    changelog = subprocess.check_output(
        ["git", "show", f"{candidate}:CHANGELOG.md"], text=True
    )
    require_release_notes(changelog, proposed)
    print("Package version increased and release notes are present.")


if __name__ == "__main__":
    main(*sys.argv[1:])
