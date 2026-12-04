"""Train separate target-supervised ViTs, then run the frozen-embedding sweeps."""

import argparse
from pathlib import Path
import subprocess
import sys


def commands(args):
    root = Path(__file__).resolve().parent
    for dataset in args.datasets:
        clients = args.cifar_clients if dataset == "cifar10" else args.femnist_clients
        pretrain = args.output / f"{dataset}-pretrain"
        command = [
            "-m", "fedrepr.train_target_vit", "--dataset", dataset,
            "--data", args.data / dataset, "--output", pretrain,
            "--clients", clients, "--data-seed", args.data_seed,
            "--seed", args.encoder_seed, "--data-fraction", args.data_fraction,
            "--epochs", args.epochs, "--batch-size", args.batch_size,
            "--workers", args.workers, "--device", args.device,
        ]
        if args.resume and (pretrain / "last.pt").exists():
            command += ["--resume", pretrain / "last.pt"]
        yield command
        # Reuse the checkpoint-compatible ViT loader. This is NOT ImageNet
        # pretraining; the provenance is recorded in the checkpoint/config.
        command = [
            "-m", "fedrepr.embedding_sweep", "--encoder", "imagenet-vit",
            "--dataset", dataset, "--data", args.data / dataset,
            "--checkpoint", pretrain / "best.pt",
            "--output", args.output / f"imagenet-vit_{dataset}",
            "--cache", args.cache, "--clients", clients,
            "--rounds", args.rounds, "--dimensions", *args.dimensions,
            "--data-seeds", args.data_seed, "--init-seeds", *args.init_seeds,
            "--batch-size", args.batch_size, "--device", args.device,
        ]
        if args.resume:
            command += ["--resume"]
        yield command
    if set(args.datasets) == {"cifar10", "femnist"}:
        yield [root / "plot_embedding_comparison.py",
               "--results", args.output, "--encoders", "imagenet-vit"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    p.add_argument("--datasets", nargs="+", choices=["cifar10", "femnist"],
                   default=["cifar10", "femnist"])
    p.add_argument("--data", type=Path, default=root / "data")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--data-fraction", type=float, default=0.5)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--rounds", type=int, default=500)
    p.add_argument("--data-seed", type=int, default=0)
    p.add_argument("--encoder-seed", type=int, default=0)
    p.add_argument("--init-seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--dimensions", type=int, nargs="+",
                   default=[2,4,6,8,10,16,24,32,40,48,56,64,96,128,192,256,384])
    p.add_argument("--cifar-clients", type=int, default=30)
    p.add_argument("--femnist-clients", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="auto")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if not 0 < args.data_fraction <= 1 or args.epochs < 1 or args.rounds < 0:
        p.error("Require fraction in (0,1], positive epochs, nonnegative rounds")
    if min(args.cifar_clients, args.femnist_clients) < 2:
        p.error("Keep the original client counts; this command does not pool clients")
    if args.batch_size < 1 or args.workers < 0:
        p.error("Require positive batch size and nonnegative workers")
    for key in ("data", "output", "cache"):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    for command in commands(args):
        argv = [sys.executable, *map(str, command)]
        print(subprocess.list2cmdline(argv), flush=True)
        if not args.dry_run:
            subprocess.run(argv, cwd=root, check=True)


if __name__ == "__main__":
    main()
