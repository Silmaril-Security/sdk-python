"""Recover partial publication using the distributions from the original build."""

import argparse
import hashlib
import json
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path

from packaging.version import Version


def expected_names(version):
    return (
        f"silmaril_security_sdk-{version}-py3-none-any.whl",
        f"silmaril_security_sdk-{version}.tar.gz",
    )


def published_files(version):
    request = urllib.request.Request(
        f"https://pypi.org/pypi/silmaril-security-sdk/{version}/json",
        headers={"Cache-Control": "no-cache"},
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            files = json.load(response)["urls"]
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise
    return {entry["filename"]: entry for entry in files}


def missing_files(version, dist, published):
    missing = []
    for name in expected_names(version):
        path = dist / name
        expected = hashlib.sha256(path.read_bytes()).hexdigest()
        entry = published.get(name)
        if entry is None:
            missing.append(path)
        elif entry.get("yanked") or entry["digests"]["sha256"] != expected:
            raise ValueError(f"PyPI file {name} is yanked or differs from the qualified build")
    return missing


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("status", "prepare", "verify"))
    parser.add_argument("version")
    parser.add_argument("--dist", type=Path, default=Path("dist"))
    parser.add_argument("--upload-dir", type=Path, default=Path("upload-dist"))
    args = parser.parse_args()
    version = str(Version(args.version))
    published = published_files(version)
    if args.command == "status":
        if published is None:
            print("missing")
        elif all(
            name in published and not published[name].get("yanked")
            for name in expected_names(version)
        ):
            print("complete")
        else:
            print("partial")
        return

    missing = missing_files(version, args.dist, published or {})
    if args.command == "prepare":
        args.upload_dir.mkdir()
        for path in missing:
            shutil.copyfile(path, args.upload_dir / path.name)
        print(f"should_upload={str(bool(missing)).lower()}")
        return

    # Registry metadata can lag behind a successful upload.
    for _ in range(12):
        if not missing:
            return
        time.sleep(5)
        missing = missing_files(version, args.dist, published_files(version) or {})
    if missing:
        raise SystemExit("PyPI is still missing: " + ", ".join(path.name for path in missing))


if __name__ == "__main__":
    main()
