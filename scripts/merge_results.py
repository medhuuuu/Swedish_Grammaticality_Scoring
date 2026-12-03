"""Merge result folders downloaded from Kaggle into results/.

Each Kaggle zip holds runs.csv, speed.csv and runs/<name>/. If the zips were extracted into
sub-folders (results/results_phaseA/, results/results_seeds/, ...), this copies them into the main
results/ folder:
    runs/<name>/   copied; a later folder wins if a run name appears twice
    runs.csv       all rows from all folders, duplicates (same time + name) dropped, sorted by time
    speed.csv      the same

Run from the repo root (the order of --folders is the order they were made in):
    python scripts/merge_results.py
    python scripts/merge_results.py --folders results_phaseA results_phaseB results_seeds results_final results_final_upload --delete
"""

import argparse
import csv
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
DEFAULT = ["results_phaseA", "results_phaseB", "results_seeds", "results_final", "results_final_upload"]


def read_rows(path):
    return list(csv.DictReader(open(path, encoding="utf-8"))) if path.exists() else []


def merge_csv(name, folders):
    rows, seen = [], set()
    for src in [RESULTS] + folders:
        for r in read_rows(src / name):
            key = (r.get("time"), r.get("name"))
            if key not in seen:
                seen.add(key)
                rows.append(r)
    if not rows:
        return 0
    rows.sort(key=lambda r: r.get("time", ""))
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(RESULTS / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--folders", nargs="+", default=DEFAULT, help="sub-folders of results/, oldest first")
    ap.add_argument("--delete", action="store_true", help="delete the sub-folders after merging")
    args = ap.parse_args()

    folders = [RESULTS / f for f in args.folders if (RESULTS / f).is_dir()]
    print("Merging:", ", ".join(f.name for f in folders) or "nothing found")
    for src in folders:
        for run in sorted((src / "runs").glob("*")) if (src / "runs").is_dir() else []:
            if run.is_dir():
                shutil.copytree(run, RESULTS / "runs" / run.name, dirs_exist_ok=True)
    print(f"runs.csv: {merge_csv('runs.csv', folders)} rows | speed.csv: {merge_csv('speed.csv', folders)} rows")
    print(f"results/runs/ now has {sum(1 for p in (RESULTS / 'runs').glob('*') if p.is_dir())} runs")
    if args.delete:
        for src in folders:
            shutil.rmtree(src)
        print("Deleted the merged sub-folders")


if __name__ == "__main__":
    main()
