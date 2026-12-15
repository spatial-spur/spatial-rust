import hashlib
import json
import subprocess
import sys
import tomllib
from io import BytesIO
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(
    not (ROOT / "scripts").is_dir() or not (ROOT / "stata").is_dir(),
    reason="release script tests require a repository checkout",
)


@pytest.fixture
def publication(monkeypatch):
    from scripts import verify_publication as pub

    info = {
        "Version": "0.9.0",
        "RemoteSha": "current",
        "_status": "success",
        "_rbuild": "4.6.2",
        "_binaries": [],
    }
    urls, seen = {}, []
    for system, arch, path, suffix in (
        ("src", "", "src/contrib", "tar.gz"),
        ("linux", "x86_64", "bin/linux/resolute-x86_64/4.6/src/contrib", "tar.gz"),
        ("linux", "aarch64", "bin/linux/resolute-aarch64/4.6/src/contrib", "tar.gz"),
        ("mac", "x86_64", "bin/macosx/sonoma-x86_64/contrib/4.6", "tgz"),
        ("mac", "aarch64", "bin/macosx/sonoma-arm64/contrib/4.6", "tgz"),
        ("win", "x86_64", "bin/windows/contrib/4.6", "zip"),
        ("win", "aarch64", "bin/windows/aarch64/contrib/4.6", "zip"),
    ):
        data = path.encode()
        digest = hashlib.sha256(data).hexdigest()
        if system == "src":
            info["_sha256"] = digest
        else:
            info["_binaries"].append(
                {
                    "os": system,
                    "arch": arch,
                    "r": "4.6.2",
                    "distro": "resolute",
                    "version": "0.9.0",
                    "commit": "current",
                    "status": "success",
                    "fileid": f"https://r2.ropensci.org/{digest}",
                }
            )
        name = f"spatialSpur_0.9.0.{suffix}"
        url = f"{pub.UNIVERSE}/{path}"
        archive = f"{name}?sha256={digest}&file="
        urls[f"{url}/PACKAGES"] = (
            f"Package: spatialSpur\nVersion: 0.9.0\nSHA256: {digest}\nPath: {archive}\n"
        ).encode()
        urls[f"{url}/{archive}/{name}"] = data

    def respond(request, timeout):
        url = request.full_url
        if url == f"{pub.UNIVERSE}/api/packages/spatialSpur":
            return BytesIO(json.dumps(info).encode())
        seen.append(url)
        return BytesIO(urls[url])

    monkeypatch.setattr(pub, "urlopen", respond)
    return pub, info, urls, seen


def test_publication_retries_only_the_incomplete_channel(publication, tmp_path, monkeypatch):
    pub, info, urls, seen = publication
    monkeypatch.setenv("GITHUB_REPOSITORY", "example/repo")
    base = "https://github.com/example/repo/releases/download/v0.9.0"
    asset = {"filename": "test.whl", "sha256": hashlib.sha256(b"wheel").hexdigest()}
    manifest = json.dumps({"distribution_version": "0.9.0", "artifacts": [asset]}).encode()
    (tmp_path / "manifest.json").write_bytes(manifest)
    urls[f"{base}/manifest.json"] = manifest
    urls[f"{base}/test.whl"] = b"wheel"
    for path in (
        "wheels/spatial-spur/index.html",
        "stata/spatial_spur.pkg",
        "stata/_spatial_spur.ado",
    ):
        file = tmp_path / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(path.encode())
        urls[f"{pub.PAGES}/{path.removesuffix('index.html')}"] = file.read_bytes()

    build = info["_binaries"][0]
    fileid = build.pop("fileid")

    def publish(delay):
        assert "fileid" not in build
        build["fileid"] = fileid

    monkeypatch.setattr(pub.time, "sleep", publish)
    args = ["verify_publication.py", str(tmp_path), "current"]
    monkeypatch.setattr(sys, "argv", [*args, "--wait-minutes", "2"])
    pub.main()
    assert build["fileid"] == fileid
    assert sorted(seen) == sorted(urls)

    monkeypatch.setattr(sys, "argv", args)
    for url in (f"{pub.PAGES}/stata/_spatial_spur.ado", f"{base}/test.whl"):
        original = urls[url]
        urls[url] = b"stale"
        with pytest.raises(SystemExit, match=url):
            pub.main()
        urls[url] = original


def test_universe_checks_all_indexes_before_downloading(publication):
    pub, info, urls, seen = publication
    wasm = {**info["_binaries"][0], "os": "wasm"}
    del wasm["arch"]
    info["_binaries"].extend([wasm, None, {"os": "linux"}])
    first, *_, last = [url for url in urls if url.endswith("PACKAGES")]
    urls[first] = b"Package: other\r\n\r\n\r\n" + urls[first].replace(b"\n", b"\r\n")
    current = urls[last]
    urls[last] = current.replace(b"0.9.0", b"0.8.0")
    with pytest.raises(ValueError, match="Stale"):
        pub.verify_universe("0.9.0", "current")
    assert all(url.endswith("PACKAGES") for url in seen)
    urls[last] = current
    seen.clear()
    pub.verify_universe("0.9.0", "current")
    assert sorted(seen) == sorted(urls)
    urls[seen[-1]] = b"corrupt"
    with pytest.raises(ValueError, match="SHA-256"):
        pub.verify_universe("0.9.0", "current")


def test_universe_retries_incomplete_or_stale_metadata(publication):
    pub, info, _, seen = publication
    with pytest.raises(ValueError, match="source"):
        pub.verify_universe("0.9.0", "previous")
    build = info["_binaries"][0]
    for record, key, value in (
        (info, "_rbuild", None),
        (info, "_sha256", ""),
        (info, "_binaries", None),
        (build, "commit", "previous"),
        (build, "version", "0.8.0"),
        (build, "arch", None),
        (build, "r", "4.7.0"),
        (build, "r", None),
        (build, "r", "4.6.invalid"),
        (build, "distro", None),
        (build, "fileid", "broken"),
        (build, "status", "pending"),
    ):
        original = record[key]
        record[key] = value
        with pytest.raises(ValueError, match="R-universe"):
            pub.verify_universe("0.9.0", "current")
        record[key] = original
    assert not seen


def test_universe_reports_only_failures_for_the_requested_release(publication):
    pub, info, _, _ = publication
    first, *_, last = info["_binaries"]
    failure = {"status": "failure", "check": "ERROR", "buildurl": "https://example.org/log"}
    info["_binaries"].extend(
        [{**first, **failure, "r": "4.7.0"}, {**last, **failure, "commit": "old"}]
    )
    pub.verify_universe("0.9.0", "current")
    first["status"] = last["status"] = "pending"
    with pytest.raises(ValueError, match="linux.*x86_64"):
        pub.verify_universe("0.9.0", "current")
    last.update(failure)
    with pytest.raises(SystemExit, match="win.*aarch64.*ERROR.*example.org/log"):
        pub.verify_universe("0.9.0", "current")
    info.update(_status="failure", _buildurl="https://example.org/source")
    with pytest.raises(SystemExit, match="source.*failure.*example.org/source"):
        pub.verify_universe("0.9.0", "current")


def test_build_python_index_generates_pep503_html_with_sha256(tmp_path):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    wheel = artifacts / "spatial_spur-0.6.0-cp311-abi3-macosx_11_0_arm64.whl"
    sdist = artifacts / "spatial_spur-0.6.0.tar.gz"
    wheel.write_bytes(b"fake-wheel-bytes")
    sdist.write_bytes(b"fake-sdist-bytes")
    out = tmp_path / "wheels"
    base_url = "https://github.com/spatial-spur/spatial-rust/releases/download/v0.6.0"

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "build_python_index.py"),
            "--output",
            str(out),
            "--base-url",
            base_url,
            str(wheel),
            str(sdist),
        ],
        check=True,
    )

    root_html = (out / "index.html").read_text(encoding="utf-8")
    assert 'href="spatial-spur/"' in root_html

    pkg_html = (out / "spatial-spur" / "index.html").read_text(encoding="utf-8")
    for path in (wheel, sdist):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        expected = f'href="{base_url}/{path.name}#sha256={digest}"'
        assert expected in pkg_html
        assert 'data-requires-python="&gt;=3.11"' in pkg_html


def test_build_stata_site_generates_multiplatform_pkg(tmp_path):
    plugins = tmp_path / "plugins"
    plugins.mkdir()
    arm = plugins / "arm.plugin"
    intel = plugins / "intel.plugin"
    arm.write_bytes(b"arm-binary")
    intel.write_bytes(b"intel-binary")
    out = tmp_path / "stata-site"

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "build_stata_site.py"),
            "--output",
            str(out),
            "--macos-arm64",
            str(arm),
            "--macos-x86-64",
            str(intel),
            "--distribution-date",
            "20261201",
        ],
        check=True,
    )

    assert (out / "stata.toc").is_file()
    assert (out / "spatial_spur_macos_arm64.plugin").read_bytes() == b"arm-binary"
    assert (out / "spatial_spur_macos_x86_64.plugin").read_bytes() == b"intel-binary"
    assert (out / "spatial_spur_LICENSE.txt").is_file()
    assert (out / "spatial_spur_THIRD_PARTY_NOTICES.txt").is_file()
    assert (out / "spatial_spur_SPI-NOTICE.txt").is_file()

    expected_version = tomllib.loads(
        (ROOT / "crates" / "spatial-stata" / "Cargo.toml").read_text(encoding="utf-8")
    )["package"]["version"]
    pkg = (out / "spatial_spur.pkg").read_text(encoding="utf-8")
    assert "v 3\n" in pkg
    assert f"d Version: {expected_version}\n" in pkg
    assert "d Distribution-Date: 20261201\n" in pkg
    assert "G MACARM64 spatial_spur_macos_arm64.plugin spatial_spur.plugin\n" in pkg
    assert "G OSX.ARM64 spatial_spur_macos_arm64.plugin spatial_spur.plugin\n" in pkg
    assert "G MACINTEL64 spatial_spur_macos_x86_64.plugin spatial_spur.plugin\n" in pkg
    assert "G OSX.X8664 spatial_spur_macos_x86_64.plugin spatial_spur.plugin\n" in pkg
    assert "h spatial_spur.plugin\n" in pkg
    assert "F spatial_spur_LICENSE.txt\n" in pkg
    assert "f spatial_spur.plugin\n" not in pkg
