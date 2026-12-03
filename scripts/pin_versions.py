"""Pin requirements to the versions installed in the current environment.

Reads requirements*.in (package names only) and writes requirements*.txt with exact versions,
plus the Python version as a comment. Run it in the environment where that part was run:
    python scripts/pin_versions.py requirements.in              # laptop: inference + evaluation
    python scripts/pin_versions.py requirements-data.in         # laptop: building the dataset
    python scripts/pin_versions.py requirements-train.in        # Kaggle: training
"""

import argparse
import platform
import re
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+", help="requirements*.in files")
    args = ap.parse_args()

    for name in args.files:
        src = ROOT / name
        lines, missing = [f"# Pinned with scripts/pin_versions.py on Python {platform.python_version()}"], []
        for line in src.read_text(encoding="utf-8").splitlines():
            package = line.split("#")[0].strip()
            if not package or "@" in package or "==" in package:  # comments, URLs, already pinned
                lines.append(line)
                continue
            try:
                lines.append(f"{package}=={version(re.sub(r'[-_.]+', '-', package))}")
            except PackageNotFoundError:
                missing.append(package)
                lines.append(f"{package}  # not installed when pinned")
        out = src.with_suffix(".txt")
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Wrote {out.name}" + (f" (not installed: {', '.join(missing)})" if missing else ""))
        print(out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
