"""Bind built artifacts to source and methods versions."""

import argparse
import hashlib
import json
import re
import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def verified_versions(parser: argparse.ArgumentParser) -> tuple[str, str]:
    crate_versions = {
        crate: tomllib.loads((ROOT / "crates" / crate / "Cargo.toml").read_text())["package"][
            "version"
        ]
        for crate in ("spatial-core", "spatial-py", "spatial-r", "spatial-stata")
    }
    r_desc = (ROOT / "r" / "spatialSpur" / "DESCRIPTION").read_text()
    r_match = re.search(r"^Version:\s*(\S+)", r_desc, re.MULTILINE)
    if not r_match:
        parser.error("could not parse Version from r/spatialSpur/DESCRIPTION")
    spec = (ROOT / "spec" / "VERSION").read_text().strip()
    stata_ado = (ROOT / "stata" / "_spatial_spur.ado").read_text()
    stata_match = re.search(r"require_spec\s+(\S+)", stata_ado)
    if not stata_match or stata_match.group(1) != spec:
        parser.error("stata/_spatial_spur.ado require_spec does not match spec/VERSION")
    versions = {**crate_versions, "r/spatialSpur": r_match.group(1)}
    unique = set(versions.values())
    if len(unique) != 1:
        parser.error(f"mismatched package versions: {versions}")
    return crate_versions["spatial-py"], spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", nargs="+", type=Path)
    args = parser.parse_args()
    if git("status", "--porcelain"):
        parser.error("commit the source tree before recording release artifacts")
    version, spec = verified_versions(parser)
    manifest = {
        "source_revision": git("rev-parse", "HEAD"),
        "distribution_version": version,
        "methods_version": spec,
        "artifacts": [],
    }
    for path in sorted(args.artifacts):
        if not path.is_file():
            parser.error(f"artifact {path} is not a file")
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        manifest["artifacts"].append(
            {"filename": path.name, "bytes": path.stat().st_size, "sha256": digest}
        )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
