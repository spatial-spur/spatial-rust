"""Verify a published release against the workflow's pages-bundle and r-dist commit."""

import argparse
import hashlib
import json
import os
import re
import time
from email import message_from_string
from http.client import HTTPException
from pathlib import Path
from urllib.request import Request, urlopen

UNIVERSE = "https://spatial-spur.r-universe.dev"
PAGES = "https://spatial-spur.github.io"


def download(url, sha256=None):
    request = Request(url, headers={"User-Agent": "spatial-spur-release-check"})
    try:
        with urlopen(request, timeout=60) as response:
            data = response.read()
    except (OSError, HTTPException) as error:
        raise ValueError(f"{url} unavailable ({error})") from error
    if sha256 is not None and hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"SHA-256 mismatch for {url}")
    return data


def verify_release(manifest, version):
    repo = os.environ.get("GITHUB_REPOSITORY", "spatial-spur/spatial-rust")
    base = f"https://github.com/{repo}/releases/download/v{version}"
    download(f"{base}/manifest.json", hashlib.sha256(manifest).hexdigest())
    for asset in json.loads(manifest)["artifacts"]:
        download(f"{base}/{asset['filename']}", asset["sha256"])


def verify_pages(bundle):
    for folder in ("wheels", "stata"):
        for path in sorted((bundle / folder).rglob("*")):
            if path.is_file():
                relative = path.relative_to(bundle).as_posix()
                if path.name == "index.html":
                    relative = relative.removesuffix(path.name)
                download(f"{PAGES}/{relative}", hashlib.sha256(path.read_bytes()).hexdigest())


def failed_build(target, check, url):
    detail = f" check={check}" if check else ""
    raise SystemExit(f"R-universe {target} status=failure{detail} {url or ''}".rstrip())


def r_series(version):
    match = re.fullmatch(r"(\d+\.\d+)\.\d+", str(version))
    return match[1] if match else None


def verify_universe(version, revision):
    info = json.loads(download(f"{UNIVERSE}/api/packages/spatialSpur"))
    if (
        not isinstance(info, dict)
        or info.get("Version") != version
        or info.get("RemoteSha") != revision
    ):
        raise ValueError(f"R-universe source is not ready for {version} at {revision}")
    if info.get("_status") == "failure":
        failed_build("source", info.get("_check"), info.get("_buildurl"))

    # Oldrel and devel binaries can coexist with those for the source build's R series.
    series = r_series(info.get("_rbuild"))
    records = info.get("_binaries")
    if info.get("_status") != "success" or not series or not isinstance(records, list):
        raise ValueError("R-universe build metadata is incomplete")
    targets = [
        (system, arch) for system in ("linux", "mac", "win") for arch in ("x86_64", "aarch64")
    ]
    binaries, failures = {}, {}
    for b in records:
        if not isinstance(b, dict) or b.get("version") != version or b.get("commit") != revision:
            continue
        key = b.get("os"), b.get("arch")
        if key not in targets or r_series(b.get("r")) != series:
            continue
        if b.get("status") == "success":
            binaries[key] = b
        elif b.get("status") == "failure":
            failures[key] = b

    # Check all failures before waiting on any pending target.
    for (system, arch), b in failures.items():
        if (system, arch) not in binaries:
            failed_build(
                f"R {series} {system} {arch}",
                b.get("check"),
                b.get("buildurl") or info.get("_buildurl"),
            )

    source_hash = info.get("_sha256")
    if not isinstance(source_hash, str) or not re.fullmatch("[0-9a-f]{64}", source_hash):
        raise ValueError("Invalid R-universe source SHA-256")
    archives = {"src/contrib": source_hash}
    for system, arch in targets:
        b = binaries.get((system, arch))
        target = f"R {series} {system} {arch}"
        if b is None:
            raise ValueError(f"Missing successful R-universe build for {target}")
        if system == "linux":
            distro = b.get("distro")
            if not isinstance(distro, str) or not re.fullmatch("[a-z0-9-]+", distro):
                raise ValueError(f"Missing R-universe distribution for {target}")
            path = f"bin/linux/{distro}-{arch}/{series}/src/contrib"
        elif system == "mac":
            # macOS indexes use the R release's SDK name, absent from the API.
            cpu = "arm64" if arch == "aarch64" else arch
            path = f"bin/macosx/sonoma-{cpu}/contrib/{series}"
        else:
            prefix = "aarch64/" if arch == "aarch64" else ""
            path = f"bin/windows/{prefix}contrib/{series}"
        fileid = re.fullmatch(r"https://.+/([0-9a-f]{64})", str(b.get("fileid")))
        if not fileid:
            raise ValueError(f"Invalid R-universe file ID for {target}")
        archives[path] = fileid[1]

    # Let all indexes catch up before fetching the much larger archives.
    downloads = []
    for path, digest in archives.items():
        base = f"{UNIVERSE}/{path}"
        stanzas = download(f"{base}/PACKAGES").decode().replace("\r\n", "\n").split("\n\n")
        entries = (message_from_string(s.lstrip()) for s in stanzas)
        pkg = next((p for p in entries if p["Package"] == "spatialSpur"), None)
        if not pkg or pkg["Version"] != version or pkg["SHA256"] != digest or not pkg["Path"]:
            raise ValueError(f"Stale or missing spatialSpur in {base}/PACKAGES")
        filename = pkg["File"] or pkg["Path"].split("?")[0]
        downloads.append((f"{base}/{pkg['Path']}/{filename}", digest))
    for url, digest in downloads:
        download(url, digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("r_dist_sha")
    parser.add_argument("--wait-minutes", type=int, default=0)
    args = parser.parse_args()
    manifest = (args.bundle / "manifest.json").read_bytes()
    version = json.loads(manifest)["distribution_version"]
    for file in ("wheels/spatial-spur/index.html", "stata/spatial_spur.pkg"):
        if not (args.bundle / file).is_file():
            parser.error(f"Missing {file} in pages-bundle")
    deadline = time.monotonic() + args.wait_minutes * 60
    for channel, check in (
        ("GitHub release", lambda: verify_release(manifest, version)),
        ("Python and Stata on Pages", lambda: verify_pages(args.bundle)),
        ("R-universe", lambda: verify_universe(version, args.r_dist_sha)),
    ):
        while True:
            try:
                check()
                print(f"Verified {channel} for {version}", flush=True)
                break
            except ValueError as error:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise SystemExit(f"{channel} verification failed. {error}") from error
                print(f"Waiting for {channel}. {error}", flush=True)
                time.sleep(min(90, remaining))


if __name__ == "__main__":
    main()
