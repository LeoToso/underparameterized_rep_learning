"""Independent per-client representation learning on the original local samples."""

import argparse
import csv
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from .data import images
from .encoders import resolve_device
from plot_all_models import SavedEmbeddings, digest, atomic_json, write_rows

FORMAT_VERSION = 1


def atomic_npz(path, **arrays):
    temporary = path.with_suffix(f".{os.getpid()}.partial")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, path)


def local_initializations(clients, seed, indices, device):
    """Each client's seed and moment matrix depend on that client alone."""
    matrices = []
    for client, index in zip(clients, indices):
        rng = np.random.default_rng(np.random.SeedSequence([seed, int(index)]))
        order = rng.permutation(len(client.x))
        a, b = np.array_split(order, 2)
        if min(len(a), len(b)) < 1:
            raise ValueError("Independent initialization needs at least two local samples")
        ca = client.x[a].T @ client.y[a] / len(a)
        cb = client.x[b].T @ client.y[b] / len(b)
        matrices.append((ca @ cb.T + cb @ ca.T) / 2)
    tensor = torch.as_tensor(np.stack(matrices), dtype=torch.float64, device=device)
    with torch.no_grad():
        vectors = torch.linalg.eigh(tensor)[1].cpu().numpy()
    return vectors


def padded_validation(clients, device):
    count = max(len(c.vx) for c in clients)
    d = clients[0].x.shape[1]
    x = np.zeros((len(clients), count, d), dtype=np.float64)
    labels = np.full((len(clients), count), -1, dtype=np.int64)
    lengths = []
    for i, c in enumerate(clients):
        x[i, :len(c.vx)] = c.vx
        labels[i, :len(c.vy)] = c.vy.argmax(1)
        lengths.append(len(c.vx))
    return (torch.as_tensor(x, device=device),
            torch.as_tensor(labels, device=device),
            torch.as_tensor(lengths, device=device))


def fit_independent_batch(clients, vectors, k, rounds, lr, ridges,
                          device, validation_every):
    """Batch computation only: no sum/average of gradients across clients.

    Ridge and stopping round are selected independently on each client's own
    validation examples. Tests are evaluated only after selection.
    """
    n, d = len(clients), clients[0].x.shape[1]
    tensor = lambda a: torch.as_tensor(a, dtype=torch.float64, device=device)
    gram = tensor(np.stack([c.x.T @ c.x / len(c.x) for c in clients]))
    cross = tensor(np.stack([c.x.T @ c.y / len(c.x) for c in clients]))
    vx, vy, lengths = padded_validation(clients, device)
    best_score = torch.full((n,), -float("inf"), dtype=torch.float64, device=device)
    best_head = torch.empty((n, k, cross.shape[-1]), dtype=torch.float64, device=device)
    best_basis = None if k == d else torch.empty((n, d, k), dtype=torch.float64, device=device)
    best_round = np.zeros(n, dtype=np.int64)
    best_ridge = np.zeros(n, dtype=np.float64)
    eye = torch.eye(k, dtype=torch.float64, device=device)
    effective_rounds = 0 if k == d else rounds
    with torch.no_grad():
        for ridge in ridges:
            b = (torch.eye(d, dtype=torch.float64, device=device).expand(n, -1, -1)
                 if k == d else tensor(vectors[:, :, -k:].copy()))
            for step in range(effective_rounds + 1):
                gb = gram @ b
                head = torch.linalg.solve(
                    b.transpose(-1, -2) @ gb + ridge * eye,
                    b.transpose(-1, -2) @ cross,
                )
                if step % validation_every == 0 or step == effective_rounds:
                    prediction = (vx @ (b @ head)).argmax(-1)
                    score = ((prediction == vy) & (vy >= 0)).sum(-1).to(torch.float64) / lengths
                    improved = score > best_score
                    if improved.any():
                        best_score[improved] = score[improved]
                        best_head[improved] = head[improved]
                        if best_basis is not None:
                            best_basis[improved] = b[improved]
                        mask = improved.cpu().numpy()
                        best_round[mask] = step
                        best_ridge[mask] = ridge
                if step < effective_rounds:
                    # The client axis stays intact. No averaging between clients.
                    gradient = (gb @ head - cross) @ head.transpose(-1, -2)
                    b = torch.linalg.qr(b - lr * gradient, mode="reduced")[0]
    heads = best_head.cpu().numpy()
    bases = None if best_basis is None else best_basis.cpu().numpy()
    accuracies = []
    for i, c in enumerate(clients):
        weights = heads[i] if bases is None else bases[i] @ heads[i]
        accuracies.append(float(np.mean((c.tx @ weights).argmax(1) == c.ty.argmax(1))))
    return dict(heads=heads, basis=bases, validation=best_score.cpu().numpy(),
                selected_round=best_round, ridge=best_ridge,
                test_accuracy=np.asarray(accuracies),
                test_sizes=np.asarray([len(c.tx) for c in clients], dtype=np.int64),
                train_sizes=np.asarray([len(c.x) for c in clients], dtype=np.int64))


def source_points(source):
    config = json.loads((source / "config.json").read_text())
    if config.get("pooled", False):
        raise ValueError("Source must be the original federated sweep")
    with (source / "metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    expected = {(d, s, k) for d in config["data_seeds"]
                for s in config["init_seeds"] for k in config["dimensions"]}
    keys = [(int(r["data_seed"]), int(r["seed"]), int(r["k"])) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError(f"Original federated source is incomplete: {source}")
    return config, rows


def aggregate_point(output, ids, data_seed, seed, k, batch_size):
    accuracy, sizes, train_sizes, validation = [], [], [], []
    for first in range(0, len(ids), batch_size):
        path = output / f"clients_{data_seed}_{seed}_{k}_{first}.npz"
        if not path.exists():
            return None
        with np.load(path) as saved:
            if int(saved["k"]) != k:
                raise ValueError(f"Saved dimension differs: {path}")
            expected_ids = ids[first:first + batch_size]
            if saved["client_ids"].tolist() != expected_ids:
                raise ValueError(f"Saved client identity changed: {path}")
            for field in ("test_accuracy", "test_sizes", "train_sizes", "validation",
                          "heads", "ridge", "selected_round"):
                if len(saved[field]) != len(expected_ids):
                    raise ValueError(f"Invalid checkpoint field {field}: {path}")
            accuracy.extend(saved["test_accuracy"])
            sizes.extend(saved["test_sizes"])
            train_sizes.extend(saved["train_sizes"])
            validation.extend(saved["validation"])
    return dict(data_seed=data_seed, seed=seed, k=k, clients=len(ids),
                train_examples=int(np.sum(train_sizes)),
                validation=float(np.mean(validation)),
                test_macro=float(np.mean(accuracy)),
                test_micro=float(np.average(accuracy, weights=sizes)),
                test_p10=float(np.quantile(accuracy, .1)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--cache", type=Path)
    p.add_argument("--client-batch-size", type=int, default=16)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.client_batch_size < 1:
        p.error("Client batch size must be positive")
    args.source = args.source.resolve()
    args.output = args.output.resolve()
    config, _ = source_points(args.source)
    device = resolve_device(args.device)
    torch.set_num_threads(4)
    provenance = dict(
        format_version=FORMAT_VERSION, scenario="independent",
        source=str(args.source),
        source_config_sha256=digest(args.source / "config.json"),
        source_metrics_sha256=digest(args.source / "metrics.csv"),
        client_batch_size=args.client_batch_size,
        validation_selection="per-client ridge and round using own validation only",
        frozen_encoder=config["encoder_metadata"],
        feature_preprocessing="same frozen affine transform as the federated source",
    )
    settings = args.output / "config.json"
    if settings.exists():
        if not args.resume:
            p.error("Output exists; add --resume")
        if json.loads(settings.read_text()) != provenance:
            raise ValueError("Resume provenance/settings differ")
    elif args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Nonempty output has no matching configuration")
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(settings, provenance)
    rows = []
    encoder = None
    for data_seed in config["data_seeds"]:
        manifest_path = args.source / f"partition_{data_seed}.json"
        manifest = json.loads(manifest_path.read_text())
        ids = manifest["ids"]
        points = {}
        for seed in config["init_seeds"]:
            for k in config["dimensions"]:
                points[seed, k] = aggregate_point(
                    args.output, ids, data_seed, seed, k, args.client_batch_size)
        if not all(points.values()):
            if encoder is None:
                encoder = SavedEmbeddings(config, args)
            clients, actual_ids, transform = images(
                config["dataset"], Path(config["data"]), data_seed,
                n=config["clients"], samples=50000, feature_dim=64, encoder=encoder,
                use_pca=False, cifar_validation_fraction=.10,
            )
            actual = dict(ids=actual_ids,
                          sizes=[[len(c.x), len(c.vx), len(c.tx)] for c in clients])
            if actual != manifest:
                raise ValueError("Client partitions differ from original federated run")
            with np.load(args.source / f"preprocessing_{data_seed}.npz") as saved:
                if set(saved.files) != set(transform) or any(
                    not np.array_equal(saved[key], value) for key, value in transform.items()):
                    raise ValueError("Frozen feature preprocessing changed")
            atomic_json(args.output / f"partition_{data_seed}.json", manifest)
            for seed in config["init_seeds"]:
                for first in range(0, len(clients), args.client_batch_size):
                    batch = clients[first:first + args.client_batch_size]
                    pending = [k for k in config["dimensions"] if
                        not (args.output / f"clients_{data_seed}_{seed}_{k}_{first}.npz").exists()]
                    if not pending:
                        continue
                    d = clients[0].x.shape[1]
                    initial = args.output / f"initial_{data_seed}_{seed}_{first}.npz"
                    vectors = None
                    if any(k < d for k in pending):
                        if initial.exists():
                            with np.load(initial) as saved:
                                if saved["client_ids"].tolist() != ids[first:first + len(batch)]:
                                    raise ValueError("Initialization client IDs differ")
                                vectors = saved["vectors"]
                        else:
                            vectors = local_initializations(
                                batch, seed, range(first, first + len(batch)), device)
                            atomic_npz(initial, vectors=vectors,
                                       client_ids=np.asarray(ids[first:first + len(batch)]))
                    for k in pending:
                        start = time.monotonic()
                        result = fit_independent_batch(
                            batch, vectors, k, config["rounds"], config["learning_rate"],
                            config["ridges"], device, config["validation_every"])
                        basis = result.pop("basis")
                        arrays = dict(**result, client_ids=np.asarray(ids[first:first + len(batch)]),
                                      basis_kind=np.asarray("identity" if basis is None else "local"),
                                      dimension=np.asarray(d), k=np.asarray(k))
                        if basis is not None:
                            arrays["basis"] = basis
                        path = args.output / f"clients_{data_seed}_{seed}_{k}_{first}.npz"
                        atomic_npz(path, **arrays)
                        print(f"{config['encoder']} {config['dataset']} independent "
                              f"data={data_seed} init={seed} k={k} "
                              f"clients={first+1}-{first+len(batch)}/{len(clients)} "
                              f"accuracy={result['test_accuracy'].mean():.4f} "
                              f"seconds={time.monotonic()-start:.1f}", flush=True)
        for seed in config["init_seeds"]:
            for k in config["dimensions"]:
                row = aggregate_point(args.output, ids, data_seed, seed, k,
                                      args.client_batch_size)
                if row is None:
                    raise ValueError("Independent checkpoint set is incomplete")
                rows.append(row)
        write_rows(args.output / "metrics.csv", rows)
    atomic_json(args.output / "complete.json",
                dict(rows=len(rows), metrics_sha256=digest(args.output / "metrics.csv")))


if __name__ == "__main__":
    main()
