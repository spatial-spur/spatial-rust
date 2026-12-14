import hashlib
import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(
    not (ROOT / "scripts").is_dir() or not (ROOT / "stata").is_dir(),
    reason="release script tests require a repository checkout",
)


def test_public_pages_must_match_the_bundle(tmp_path, monkeypatch):
    from scripts import verify_publication as publication

    bundle, site = tmp_path / "bundle", tmp_path / "site"
    monkeypatch.setattr(publication, "PAGES", site.as_uri())
    for root in (bundle, site):
        (root / "stata").mkdir(parents=True)
        (root / "stata/_spatial_spur.ado").write_bytes(b"current")
    publication.verify_pages(bundle)
    (site / "stata/_spatial_spur.ado").write_bytes(b"stale")
    with pytest.raises(ValueError, match="_spatial_spur.ado"):
        publication.verify_pages(bundle)


def test_r_universe_requires_matching_source_and_six_release_binaries(tmp_path, monkeypatch):
    from scripts import verify_publication as publication

    monkeypatch.setattr(publication, "UNIVERSE", tmp_path.as_uri())
    api = tmp_path / "api/packages/spatialSpur"
    api.parent.mkdir(parents=True)
    digest = hashlib.sha256(b"built").hexdigest()
    build = {
        "r": "4.6.2",
        "version": "0.9.0",
        "commit": "current",
        "status": "success",
        "distro": "resolute",
        "fileid": f"https://r2.ropensci.org/{digest}",
    }
    binaries = [
        {**build, "os": os, "arch": arch}
        for os in ("linux", "mac", "win")
        for arch in ("x86_64", "aarch64")
    ]
    package = {
        "Version": "0.9.0",
        "RemoteSha": "current",
        "_status": "success",
        "_rbuild": "4.6.2",
        "_sha256": digest,
        "_binaries": binaries,
    }
    api.write_text(json.dumps(package))
    with pytest.raises(ValueError, match="source"):
        publication.verify_universe("0.9.0", "previous")
    index = tmp_path / "src/contrib/PACKAGES"
    index.parent.mkdir(parents=True)
    index.write_text(f"Package: spatialSpur\nVersion: 0.8.0\nSHA256: {digest}\nPath: old\n")
    with pytest.raises(ValueError, match="Stale"):
        publication.verify_universe("0.9.0", "current")
    for field, value in (
        ("commit", "previous"),
        ("status", "failure"),
        ("version", "0.8.0"),
        ("r", "4.7.0"),
    ):
        package["_binaries"] = [*binaries[:-1], {**binaries[-1], field: value}]
        api.write_text(json.dumps(package))
        with pytest.raises(ValueError, match="win.*aarch64"):
            publication.verify_universe("0.9.0", "current")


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
