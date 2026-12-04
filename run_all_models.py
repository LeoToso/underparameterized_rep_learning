"""Resume/train four encoder comparisons, pooled controls, and three-panel figures."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

DIMENSIONS = [2,4,6,8,10,16,24,32,40,48,56,64,96,128,192,256,384]


def check_existing(folder, args, encoder, dataset):
    """Reuse only complete matching federated sweeps; never modify source runs."""
    config = json.loads((folder / "config.json").read_text())
    expected = dict(encoder=encoder, dataset=dataset, dimensions=args.dimensions,
                    data_seeds=[args.data_seed], init_seeds=args.init_seeds,
                    rounds=args.rounds,
                    clients=args.cifar_clients if dataset == "cifar10" else args.femnist_clients)
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"{folder}: {key} differs from requested settings")
    if config.get("pooled", False):
        raise ValueError(f"{folder}: expected federated results")
    with (folder / "metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    wanted = {(args.data_seed, s, k) for s in args.init_seeds for k in args.dimensions}
    keys = [(int(r["data_seed"]), int(r["seed"]), int(r["k"])) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != wanted:
        raise ValueError(f"{folder}: run is incomplete; let the current job finish first")
    for d, s, k in wanted:
        if not (folder / f"model_{d}_{s}_{k}.npz").is_file():
            raise ValueError(f"{folder}: missing saved model for {d}/{s}/{k}")
    return config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    p.add_argument("--data", type=Path, default=root / "data")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--public-results", type=Path,
                   help="Optional completed DINOv2/iBOT sweep root")
    p.add_argument("--dinov3-results", type=Path,
                   help="Optional completed DINOv3 sweep root")
    p.add_argument("--target-results", type=Path, required=True,
                   help="Existing or new target-pretraining and sweep directory")
    p.add_argument("--dinov3-repo", type=Path, required=True)
    p.add_argument("--dinov3-checkpoint", type=Path, required=True)
    p.add_argument("--encoders", nargs="+",
                   choices=["dinov2","ibot","dinov3","target-vit"],
                   default=["dinov2","ibot","dinov3","target-vit"])
    p.add_argument("--dimensions", type=int, nargs="+", default=DIMENSIONS)
    p.add_argument("--init-seeds", type=int, nargs="+", default=[0,1,2])
    p.add_argument("--data-seed", type=int, default=0)
    p.add_argument("--rounds", type=int, default=500)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--data-fraction", type=float, default=.5)
    p.add_argument("--encoder-seed", type=int, default=0)
    p.add_argument("--cifar-clients", type=int, default=30)
    p.add_argument("--femnist-clients", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--timing-rounds", type=int, default=10)
    p.add_argument("--timing-warmup", type=int, default=2)
    p.add_argument("--payload-bytes", type=int, choices=[4,8], default=8)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    for key, value in vars(args).copy().items():
        if isinstance(value, Path):
            setattr(args, key, value.expanduser().resolve())
    if not 0 < args.data_fraction <= 1 or min(args.epochs,args.batch_size,args.timing_rounds) < 1:
        p.error("Require fraction in (0,1] and positive epochs, batch and timing rounds")
    if args.rounds < 0 or min(args.workers,args.timing_warmup) < 0:
        p.error("Rounds, workers and warmup must be nonnegative")
    if min(args.cifar_clients,args.femnist_clients) < 2:
        p.error("Use the original client counts; pooled controls are created separately")
    if (not args.dimensions or len(set(args.dimensions)) != len(args.dimensions)
            or any(k < 1 or k > 384 for k in args.dimensions)):
        p.error("Use unique dimensions between 1 and 384")
    if len(set(args.init_seeds)) != len(args.init_seeds):
        p.error("Use unique initialization seeds")
    sources = {"dinov2":args.public_results, "ibot":args.public_results,
               "dinov3":args.dinov3_results}
    # Fail before launching jobs if explicitly supplied source runs are incomplete.
    for encoder in args.encoders:
        if sources.get(encoder):
            for dataset in ("cifar10","femnist"):
                check_existing(sources[encoder] / f"{encoder}_{dataset}",
                               args, encoder, dataset)
    def run(command):
        argv = [sys.executable, *map(str, command)]
        print(subprocess.list2cmdline(argv), flush=True)
        if not args.dry_run:
            subprocess.run(argv, cwd=root, check=True)
    settings = {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()
                if k not in ("resume","dry_run")}
    if not args.dry_run:
        args.output.mkdir(parents=True, exist_ok=True)
        config_path = args.output / "suite_config.json"
        if config_path.exists():
            if not args.resume:
                p.error("Output exists; add --resume")
            if json.loads(config_path.read_text()) != settings:
                p.error("Suite configuration differs; use original settings or a new output")
        config_path.write_text(json.dumps(settings,indent=2))
    if "target-vit" in args.encoders:
        command = [root/"run_target_pretraining.py",
                   "--data",args.data,"--output",args.target_results,"--cache",args.cache,
                   "--data-fraction",args.data_fraction,"--epochs",args.epochs,
                   "--rounds",args.rounds,"--data-seed",args.data_seed,
                   "--encoder-seed",args.encoder_seed,
                   "--init-seeds",*args.init_seeds,"--dimensions",*args.dimensions,
                   "--cifar-clients",args.cifar_clients,"--femnist-clients",args.femnist_clients,
                   "--batch-size",args.batch_size,"--workers",args.workers,
                   "--device",args.device,"--resume"]
        run(command)
    entries = []
    for encoder in args.encoders:
        loader = "imagenet-vit" if encoder == "target-vit" else encoder
        for dataset, clients in (("cifar10",args.cifar_clients),
                                 ("femnist",args.femnist_clients)):
            source = sources.get(encoder)
            if encoder == "target-vit":
                federated = args.target_results / f"imagenet-vit_{dataset}"
            elif source:
                federated = source / f"{encoder}_{dataset}"
            else:
                federated = args.output / "sweeps" / f"{encoder}_{dataset}_federated"
            checkpoint = (args.target_results / f"{dataset}-pretrain" / "best.pt"
                          if encoder == "target-vit" else
                          args.dinov3_checkpoint if encoder == "dinov3" else None)
            for scenario in ("federated","pooled"):
                folder = (federated if scenario == "federated" else
                          args.output/"sweeps"/f"{encoder}_{dataset}_pooled")
                if scenario == "federated" and (source or encoder == "target-vit"):
                    if not args.dry_run:
                        check_existing(folder,args,loader,dataset)
                else:
                    command = ["-m","fedrepr.embedding_sweep","--encoder",loader,
                               "--dataset",dataset,"--data",args.data/dataset,
                               "--output",folder,"--cache",args.cache,"--clients",clients,
                               "--rounds",args.rounds,"--dimensions",*args.dimensions,
                               "--data-seeds",args.data_seed,"--init-seeds",*args.init_seeds,
                               "--batch-size",args.batch_size,"--device",args.device,"--resume"]
                    if checkpoint:
                        command += ["--checkpoint",checkpoint]
                    if encoder == "dinov3":
                        command += ["--dinov3-repo",args.dinov3_repo]
                    if scenario == "pooled":
                        command += ["--pooled"]
                    run(command)
                entries.append(dict(encoder=encoder,dataset=dataset,scenario=scenario,
                                    folder=str(folder)))
    if not args.dry_run:
        (args.output/"experiments.json").write_text(json.dumps(entries,indent=2))
    run([root/"plot_all_models.py","--suite",args.output,"--device",args.device,
         "--cache",args.cache,
         "--rounds",args.timing_rounds,"--warmup",args.timing_warmup,
         "--payload-bytes",args.payload_bytes])


if __name__ == "__main__":
    main()
