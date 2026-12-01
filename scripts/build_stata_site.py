"""Assemble a multi-platform Stata net-install directory with platform-specific plugins."""

import argparse
import datetime
import shutil
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Official Stata `usersite` `G` platform codes per target architecture.
PLATFORMS: list[tuple[str, str, tuple[str, ...]]] = [
    ("macos_arm64", "spatial_spur_macos_arm64.plugin", ("MACARM64", "OSX.ARM64")),
    ("macos_x86_64", "spatial_spur_macos_x86_64.plugin", ("MACINTEL64", "OSX.X8664")),
    ("windows_x86_64", "spatial_spur_windows_x86_64.plugin", ("WIN64",)),
    ("linux_x86_64", "spatial_spur_linux_x86_64.plugin", ("LINUX64",)),
]

NOTICES: list[tuple[str, str]] = [
    ("LICENSE", "spatial_spur_LICENSE.txt"),
    ("crates/spatial-py/THIRD_PARTY_NOTICES.txt", "spatial_spur_THIRD_PARTY_NOTICES.txt"),
    ("crates/spatial-stata/c/SPI-NOTICE", "spatial_spur_SPI-NOTICE.txt"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--distribution-date",
        default=datetime.datetime.now(datetime.UTC).strftime("%Y%m%d"),
        help="YYYYMMDD date for the Stata package Distribution-Date header",
    )
    for key, _, _ in PLATFORMS:
        parser.add_argument(f"--{key.replace('_', '-')}", dest=key, type=Path)
    args = parser.parse_args()

    selected = []
    for key, dest_name, codes in PLATFORMS:
        src = getattr(args, key)
        if src is not None:
            if not src.is_file():
                parser.error(f"plugin for {key} does not exist: {src}")
            selected.append((src, dest_name, codes))
    if not selected:
        parser.error("supply at least one platform plugin")

    version = tomllib.loads(
        (ROOT / "crates" / "spatial-stata" / "Cargo.toml").read_text(encoding="utf-8")
    )["package"]["version"]

    out: Path = args.output
    out.mkdir(parents=True, exist_ok=True)

    stata_dir = ROOT / "stata"
    shutil.copy2(stata_dir / "stata.toc", out / "stata.toc")

    ados = sorted(p.name for p in stata_dir.glob("*.ado"))
    helps = sorted(p.name for p in stata_dir.glob("*.sthlp"))
    for name in (*ados, *helps):
        shutil.copy2(stata_dir / name, out / name)
    for rel_src, dest_name in NOTICES:
        shutil.copy2(ROOT / rel_src, out / dest_name)

    pkg_lines = [
        "v 3",
        "d Spatial SPUR for Stata",
        "d SCPC inference, SPUR diagnostics, transformations, and half-life confidence sets.",
        f"d Version: {version}",
        f"d Distribution-Date: {args.distribution_date}",
        "d Requires: Stata version 16",
        "d Author: Paul David Boll, Daniel Goettlich, Sascha O. Becker, and Hans-Joachim Voth",
        "d Support: https://github.com/spatial-spur/spatial-rust",
        *(f"f {name}" for name in ados),
        *(f"f {name}" for name in helps),
        *(f"F {dest_name}" for _, dest_name in NOTICES),
    ]
    for src, dest_name, codes in selected:
        shutil.copy2(src, out / dest_name)
        for code in codes:
            pkg_lines.append(f"G {code} {dest_name} spatial_spur.plugin")
    pkg_lines.append("h spatial_spur.plugin")

    (out / "spatial_spur.pkg").write_text(
        "\n".join(pkg_lines) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
