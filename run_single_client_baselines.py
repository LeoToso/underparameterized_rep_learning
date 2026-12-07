"""Retrain only independent client baselines; preserve all federated results."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

from plot_all_models import atomic_json, digest, write_rows
from fedrepr.independent_sweep import source_points


def main():
    root = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--cache", type=Path)
    p.add_argument("--client-batch-size", type=int, default=16)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    args.suite = args.suite.resolve()
    args.output = (args.output or args.suite/"single-client").resolve()
    if args.client_batch_size < 1:
        p.error("Client batch size must be positive")
    entries = [e for e in json.loads((args.suite/"experiments.json").read_text())
               if e["scenario"] == "federated"]
    if not entries:
        p.error("No original federated runs found")
    expected_entries = {(e["encoder"],e["dataset"]) for e in entries}
    if len(expected_entries) != len(entries):
        p.error("Duplicate federated entries")
    analysis = args.suite/"analysis/three_panel_metrics.csv"
    complete = json.loads((args.suite/"analysis/complete.json").read_text())
    if complete["metrics_sha256"] != digest(analysis):
        raise ValueError("Original analysis CSV does not match completion record")
    # Validate every source before launching any training.
    for entry in entries:
        source_points(Path(entry["folder"]))
    settings = dict(suite=str(args.suite), entries=entries,
                    client_batch_size=args.client_batch_size,
                    federated_analysis_sha256=digest(analysis))
    if not args.dry_run:
        args.output.mkdir(parents=True, exist_ok=True)
        config = args.output/"config.json"
        if config.exists() and json.loads(config.read_text()) != settings:
            raise ValueError("Independent-client output settings differ")
        atomic_json(config, settings)
    def run(command):
        argv = [sys.executable,*map(str,command)]
        print(subprocess.list2cmdline(argv), flush=True)
        if not args.dry_run:
            subprocess.run(argv, cwd=root, check=True)
    rows = []
    for entry in entries:
        output = args.output/"sweeps"/f"{entry['encoder']}_{entry['dataset']}"
        command = ["-m","fedrepr.independent_sweep","--source",entry["folder"],
                   "--output",output,"--device",args.device,
                   "--client-batch-size",args.client_batch_size,"--resume"]
        if args.cache:
            command += ["--cache",args.cache.resolve()]
        run(command)
        if not args.dry_run:
            with (output/"metrics.csv").open() as f:
                for row in csv.DictReader(f):
                    rows.append(dict(encoder=entry["encoder"],dataset=entry["dataset"],
                                     scenario="independent",**row))
    if not args.dry_run:
        write_rows(args.output/"metrics.csv",rows)
        atomic_json(args.output/"complete.json",dict(
            rows=len(rows),metrics_sha256=digest(args.output/"metrics.csv"),
            federated_analysis_sha256=digest(analysis)))
    run([root/"plot_all_models.py","--suite",args.suite,"--plot-only",
         "--single-client-results",args.output])


if __name__ == "__main__":
    main()
