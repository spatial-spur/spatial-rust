"""Generate a static PEP 503 wheel/sdist index pointing at GitHub Release assets."""

import argparse
import hashlib
import html
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("artifacts", nargs="+", type=Path)
    args = parser.parse_args()

    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    package_name = re.sub(r"[-_.]+", "-", project["name"]).lower()
    requires_python = project["requires-python"]
    base_url = args.base_url.rstrip("/")

    links = []
    for path in sorted(args.artifacts, key=lambda p: p.name):
        if not path.is_file():
            parser.error(f"artifact {path} is not a file")
        with path.open("rb") as fh:
            digest = hashlib.file_digest(fh, "sha256").hexdigest()
        href = html.escape(f"{base_url}/{path.name}#sha256={digest}", quote=True)
        req = html.escape(requires_python, quote=True)
        label = html.escape(path.name)
        links.append(f'    <a href="{href}" data-requires-python="{req}">{label}</a><br>')

    pkg_dir = args.output / package_name
    pkg_dir.mkdir(parents=True, exist_ok=True)
    (args.output / "index.html").write_text(
        "\n".join(
            [
                "<!DOCTYPE html>",
                "<html>",
                '  <head><meta charset="utf-8"><title>Simple Index</title></head>',
                "  <body>",
                f'    <a href="{html.escape(package_name, quote=True)}/">{html.escape(package_name)}</a>',
                "  </body>",
                "</html>",
                "",
            ]
        ),
        encoding="utf-8",
        newline="\n",
    )
    (pkg_dir / "index.html").write_text(
        "\n".join(
            [
                "<!DOCTYPE html>",
                "<html>",
                f'  <head><meta charset="utf-8"><title>Links for {html.escape(package_name)}</title></head>',
                "  <body>",
                f"    <h1>Links for {html.escape(package_name)}</h1>",
                *links,
                "  </body>",
                "</html>",
                "",
            ]
        ),
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
