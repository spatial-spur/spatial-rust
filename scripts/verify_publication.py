"""Verify a published release against the workflow's pages-bundle and r-dist commit."""

import argparse
import hashlib
import json
import os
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
                relative = path.relative_to(bundle).as_posix().removesuffix("index.html")
                download(f"{PAGES}/{relative}", hashlib.sha256(path.read_bytes()).hexdigest())


def verify_universe(version, revision):
    info = json.loads(download(f"{UNIVERSE}/api/packages/spatialSpur"))
    if (info.get("Version"), info.get("RemoteSha"), info.get("_status")) != (
        version,
        revision,
        "success",
    ):
        raise ValueError(f"R-universe source is not ready for {version} at {revision}")

    # Match the R-release series used for the source build. Oldrel and devel
    # binaries can coexist with it and must never stand in for a missing target.
    series = info["_rbuild"].rsplit(".", 1)[0]
    binaries = {
        (b["os"], b["arch"]): b
        for b in info.get("_binaries", [])
        if b["version"] == version
        and b["commit"] == revision
        and b["status"] == "success"
        and b["r"].startswith(series + ".")
    }
    archives = {"src/contrib": info["_sha256"]}
    for arch in ("x86_64", "aarch64"):
        for system in ("linux", "mac", "win"):
            binary = binaries.get((system, arch))
            if binary is None:
                raise ValueError(f"Missing successful R {series} build for {system} {arch}")
            if system == "linux":
                path = f"bin/linux/{binary['distro']}-{arch}/{series}/src/contrib"
            elif system == "mac":
                cpu = "arm64" if arch == "aarch64" else arch
                path = f"bin/macosx/sonoma-{cpu}/contrib/{series}"
            else:
                prefix = "aarch64/" if arch == "aarch64" else ""
                path = f"bin/windows/{prefix}contrib/{series}"
            archives[path] = binary["fileid"].rsplit("/", 1)[1]

    for path, digest in archives.items():
        base = f"{UNIVERSE}/{path}"
        records = download(f"{base}/PACKAGES").decode().split("\n\n")
        entry = next((s for s in records if s.startswith("Package: spatialSpur\n")), "")
        pkg = message_from_string(entry)
        if pkg["Version"] != version or pkg["SHA256"] != digest or not pkg["Path"]:
            raise ValueError(f"Stale or missing spatialSpur in {base}/PACKAGES")
        filename = pkg["File"] or pkg["Path"].split("?")[0]
        download(f"{base}/{pkg['Path']}/{filename}", digest)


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
