"""Create accuracy, update-time and communication panels from saved FedRep runs.

Run from the experiment repository. This script writes only to --output.
It reuses saved bases and validation-selected ridge strengths and times fresh,
synchronized alternating updates for every k, including the full dimension.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from scipy.stats import t


def communication_bytes(clients, dimension, k, bytes_per_scalar):
    # One gradient upload and one representation download per participating client.
    return 2 * clients * dimension * k * bytes_per_scalar


def benchmark_rounds(
    gram, cross, basis, ridge, device, warmup, rounds, learning_rate=0.03
):
    def tensor(value):
        return torch.as_tensor(value, dtype=torch.float64, device=device)

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    b = tensor(basis.copy())
    identity = torch.eye(b.shape[1], dtype=torch.float64, device=device)
    samples = []
    with torch.no_grad():
        for step in range(warmup + rounds):
            synchronize()
            start = time.perf_counter()
            gradient = torch.zeros_like(b)
            for first in range(0, len(gram), 32):
                g = tensor(gram[first : first + 32])
                z = tensor(cross[first : first + 32])
                gb = g @ b
                h = torch.linalg.solve(b.T @ gb + ridge * identity, b.T @ z)
                gradient += ((gb @ h - z) @ h.transpose(-1, -2)).sum(0)
            b = torch.linalg.qr(
                b - learning_rate * gradient / len(gram), mode="reduced"
            )[0]
            synchronize()
            duration = time.perf_counter() - start
            if step >= warmup:
                samples.append(duration)
    return np.asarray(samples)


def interval(rows, field):
    data_seeds = sorted({int(row["data_seed"]) for row in rows})
    if len(data_seeds) > 1:
        values = [
            np.mean([float(r[field]) for r in rows if int(r["data_seed"]) == seed])
            for seed in data_seeds
        ]
    else:
        values = [float(row[field]) for row in rows]
    values = np.asarray(values)
    mean = float(values.mean())
    half = (
        float(t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values)))
        if len(values) > 1
        else 0.0
    )
    return mean, half, len(values)


def plot_panels(rows, destination):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for encoder in sorted({r["encoder"] for r in rows}):
        for dataset in sorted({r["dataset"] for r in rows if r["encoder"] == encoder}):
            selected = [
                r for r in rows if r["encoder"] == encoder and r["dataset"] == dataset
            ]
            ks = sorted({int(r["k"]) for r in selected})
            fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), layout="constrained")
            for axis, field, scale, label in zip(
                axes,
                ("test_macro", "mean_round_seconds", "communication_bytes"),
                (100.0, 1.0, 1.0 / 2**20),
                (
                    "Mean client test accuracy (%)",
                    "Mean alternating-round time (s)",
                    "Communication per round (MiB)",
                ),
            ):
                means, widths = [], []
                for k in ks:
                    group = [r for r in selected if int(r["k"]) == k]
                    mean, half, _ = interval(group, field)
                    means.append(scale * mean)
                    widths.append(scale * half)
                means, widths = np.asarray(means), np.asarray(widths)
                axis.plot(ks, means, "o-", color="#2563eb", markersize=3)
                axis.fill_between(
                    ks, means - widths, means + widths, color="#2563eb", alpha=0.2
                )
                axis.set(xlabel="Representation dimension k", ylabel=label)
                axis.spines[["top", "right"]].set_visible(False)
                axis.grid(axis="y", alpha=0.18)
                if field != "test_macro":
                    axis.set_ylim(bottom=0)
            title = "CIFAR" if dataset == "cifar10" else "FEMNIST"
            fig.suptitle(f"{encoder} · {title}")
            for extension in ("png", "pdf"):
                fig.savefig(
                    destination / f"{encoder}_{dataset}_three_panels.{extension}",
                    dpi=220,
                    bbox_inches="tight",
                )
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--results", type=Path, default=Path("embedding-runs/public"))
    parser.add_argument("--output", type=Path, default=Path("three-panel-results"))
    parser.add_argument("--encoders", nargs="+", default=["dinov2", "ibot"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--payload-bytes", choices=[4, 8], type=int, default=8)
    args = parser.parse_args()
    if args.rounds < 1 or args.warmup < 0:
        parser.error("Use positive measured rounds and nonnegative warmup")
    if args.output.exists():
        parser.error("Choose a new --output folder")
    sys.path.insert(0, str(args.repo.resolve()))
    from fedrepr.data import images
    from fedrepr.encoders import FrozenEncoder, resolve_device

    device = resolve_device(args.device)
    args.output.mkdir(parents=True)
    (args.output / "benchmark_config.json").write_text(
        json.dumps(vars(args), default=str, indent=2)
    )
    rows = []
    for encoder_name in args.encoders:
        for dataset in ("cifar10", "femnist"):
            folder = args.results / f"{encoder_name}_{dataset}"
            config = json.loads((folder / "config.json").read_text())
            with (folder / "metrics.csv").open(newline="") as handle:
                results = list(csv.DictReader(handle))
            expected = {
                (d, s, k)
                for d in config["data_seeds"]
                for s in config["init_seeds"]
                for k in config["dimensions"]
            }
            keys = [(int(r["data_seed"]), int(r["seed"]), int(r["k"])) for r in results]
            if len(keys) != len(set(keys)) or set(keys) != expected:
                raise ValueError(f"Incomplete or duplicate points in {folder}")
            encoder = FrozenEncoder(
                encoder_name,
                Path(config["cache"]),
                config.get("checkpoint"),
                config.get("dinov3_repo"),
                args.device,
                config["batch_size"],
                config["image_size"],
            )
            if (
                encoder.metadata["checkpoint_sha256"]
                != config["encoder_metadata"]["checkpoint_sha256"]
            ):
                raise ValueError("Encoder checkpoint differs from the training run")
            for data_seed in config["data_seeds"]:
                clients, ids, _ = images(
                    dataset,
                    Path(config["data"]),
                    data_seed,
                    n=config["clients"],
                    samples=50000,
                    feature_dim=64,
                    encoder=encoder,
                    use_pca=False,
                    cifar_validation_fraction=0.10,
                )
                manifest = json.loads(
                    (folder / f"partition_{data_seed}.json").read_text()
                )
                if ids != manifest["ids"] or manifest["sizes"] != [
                    [len(c.x), len(c.vx), len(c.tx)] for c in clients
                ]:
                    raise ValueError("Client/data split differs from the training run")
                gram = np.stack([c.x.T @ c.x / len(c.x) for c in clients])
                cross = np.stack([c.x.T @ c.y / len(c.x) for c in clients])
                group = [r for r in results if int(r["data_seed"]) == data_seed]
                # Deterministic randomized order reduces systematic warm-cache/order effects.
                for index in np.random.default_rng(0).permutation(len(group)):
                    row = group[index]
                    seed, k = int(row["seed"]), int(row["k"])
                    with np.load(folder / f"model_{data_seed}_{seed}_{k}.npz") as saved:
                        basis = saved["basis"]
                    times = benchmark_rounds(
                        gram,
                        cross,
                        basis,
                        float(row["ridge"]),
                        device,
                        args.warmup,
                        args.rounds,
                        config.get("learning_rate", 0.03),
                    )
                    d = clients[0].x.shape[1]
                    rows.append(
                        dict(
                            encoder=encoder_name,
                            dataset=dataset,
                            data_seed=data_seed,
                            seed=seed,
                            k=k,
                            d=d,
                            clients=len(clients),
                            test_macro=float(row["test_macro"]),
                            mean_round_seconds=float(times.mean()),
                            round_time_sd=(
                                float(times.std(ddof=1)) if len(times) > 1 else 0.0
                            ),
                            measured_rounds=args.rounds,
                            warmup_rounds=args.warmup,
                            communication_bytes=communication_bytes(
                                len(clients), d, k, args.payload_bytes
                            ),
                            bytes_per_scalar=args.payload_bytes,
                            basis_sha256=hashlib.sha256(basis.tobytes()).hexdigest(),
                        )
                    )
                    temporary = args.output / "three_panel_metrics.partial"
                    with temporary.open("w", newline="") as handle:
                        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                        writer.writeheader()
                        writer.writerows(rows)
                    temporary.replace(args.output / "three_panel_metrics.csv")
                    print(
                        f"{encoder_name} {dataset} seed={seed} k={k}: {times.mean():.4f} s/round",
                        flush=True,
                    )
    plot_panels(rows, args.output)


if __name__ == "__main__":
    main()
