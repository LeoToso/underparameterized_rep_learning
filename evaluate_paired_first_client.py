"""Evaluate saved federated and local models on the same first client's test set."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from train_first_client import load_first_client
from fedrepr.independent_sweep import source_points
from plot_all_models import atomic_json, digest, render, write_rows


def accuracy(client, weights):
    return float(np.mean((client.tx @ weights).argmax(1) == client.ty.argmax(1)))


def local_weights(saved):
    head = saved["heads"][0]
    return head if str(saved["basis_kind"]) == "identity" else saved["basis"][0] @ head


def ridge_solution(client, ridge):
    n,d = client.x.shape
    return np.linalg.solve(client.x.T @ client.x / n + ridge * np.eye(d),
                           client.x.T @ client.y / n)


def endpoint_check(client, federated, local, fed_ridge, local_ridge):
    reference_fed = ridge_solution(client, fed_ridge)
    reference_local = ridge_solution(client, local_ridge)
    fed_error = float(np.max(np.abs(federated-reference_fed)))
    local_error = float(np.max(np.abs(local-reference_local)))
    if not np.allclose(federated, reference_fed, atol=1e-7, rtol=1e-5):
        raise ValueError("Full-dimensional federated head differs from local ridge solution")
    if not np.allclose(local, reference_local, atol=1e-7, rtol=1e-5):
        raise ValueError("Full-dimensional independent head differs from local ridge solution")
    return dict(federated_ridge=fed_ridge, single_client_ridge=local_ridge,
                same_selected_ridge=bool(fed_ridge == local_ridge),
                federated_max_weight_error=fed_error,
                single_client_max_weight_error=local_error,
                federated_accuracy=accuracy(client,federated),
                single_client_accuracy=accuracy(client,local),
                single_client_accuracy_at_federated_ridge=accuracy(client,reference_fed))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", type=Path, required=True)
    p.add_argument("--single-client-results", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--device", default="cpu",
                   help="Only used for recovering missing embeddings, not training")
    args = p.parse_args()
    args.suite = args.suite.resolve()
    args.single_client_results = (
        args.single_client_results or args.suite/"first-client-training").resolve()
    args.output = (args.output or args.suite/"paired-first-client").resolve()
    if args.output in (args.suite, args.single_client_results):
        p.error("Use a separate evaluation output directory")
    analysis = args.suite/"analysis/three_panel_metrics.csv"
    original_complete = json.loads((args.suite/"analysis/complete.json").read_text())
    if original_complete["metrics_sha256"] != digest(analysis):
        raise ValueError("Original federated analysis changed")
    local_csv = args.single_client_results/"metrics.csv"
    local_complete = json.loads((args.single_client_results/"complete.json").read_text())
    if (local_complete["metrics_sha256"] != digest(local_csv)
            or local_complete["federated_analysis_sha256"] != digest(analysis)):
        raise ValueError("Single-client results or source provenance changed")
    first_config = json.loads((args.single_client_results/"config.json").read_text())
    if first_config.get("experiment") != "train-first-client-only":
        raise ValueError("Use the fresh first-client-only experiment")
    with analysis.open() as f:
        cost_rows = [r for r in csv.DictReader(f) if r["scenario"]=="federated"]
    with local_csv.open() as f:
        local_rows = list(csv.DictReader(f))
    key = lambda r: (r["encoder"],r["dataset"],int(r["data_seed"]),
                     int(r["seed"]),int(r["k"]))
    costs = {key(r):r for r in cost_rows}
    local_lookup = {key(r):r for r in local_rows}
    if (len(costs)!=len(cost_rows) or len(local_lookup)!=len(local_rows)
            or set(costs)!=set(local_lookup)):
        raise ValueError("Federated and first-client result grids differ")
    entries = [e for e in json.loads((args.suite/"experiments.json").read_text())
               if e["scenario"]=="federated"]
    rows, diagnostics, populations = [], [], []
    for entry in entries:
        source = Path(entry["folder"])
        config, source_rows = source_points(source)
        folder = args.single_client_results/"sweeps"/f"{entry['encoder']}_{entry['dataset']}"
        provenance = json.loads((folder/"config.json").read_text())
        if (provenance.get("participating_clients") != 1
                or provenance["source_config_sha256"] != digest(source/"config.json")
                or provenance["source_metrics_sha256"] != digest(source/"metrics.csv")):
            raise ValueError("First-client checkpoint provenance differs")
        for data_seed in config["data_seeds"]:
            client, client_id = load_first_client(source,config,data_seed,args)
            populations.append(dict(encoder=entry["encoder"],dataset=entry["dataset"],
                data_seed=data_seed,client_id=client_id,
                train_examples=len(client.x),validation_examples=len(client.vx),
                test_examples=len(client.tx)))
            group = [r for r in source_rows if int(r["data_seed"])==data_seed]
            for source_row in group:
                seed,k = int(source_row["seed"]),int(source_row["k"])
                identity = (entry["encoder"],entry["dataset"],data_seed,seed,k)
                local_row = local_lookup[identity]
                if local_row["client_id"] != client_id or int(local_row["clients"])!=1:
                    raise ValueError("Mismatched single-client identity")
                with np.load(source/f"model_{data_seed}_{seed}_{k}.npz") as saved:
                    federated = saved["weights"][0]
                with np.load(folder/f"model_{data_seed}_{seed}_{k}.npz") as saved:
                    if saved["client_ids"].tolist()!=[client_id]:
                        raise ValueError("Mismatched local model client")
                    independent = local_weights(saved)
                local_score = accuracy(client,independent)
                if abs(local_score-float(local_row["test_macro"]))>1e-12:
                    raise ValueError("Local test score differs when reevaluated")
                fed_score = accuracy(client,federated)
                common = dict(encoder=entry["encoder"],dataset=entry["dataset"],
                    data_seed=data_seed,seed=seed,k=k,client_id=client_id,
                    test_examples=len(client.tx))
                rows.append(dict(**common,scenario="federated",test_macro=fed_score,
                    mean_round_seconds=costs[identity]["mean_round_seconds"],
                    communication_bytes=costs[identity]["communication_bytes"]))
                rows.append(dict(**common,scenario="independent",test_macro=local_score,
                    mean_round_seconds="",communication_bytes=""))
                if k==client.x.shape[1]:
                    diagnostics.append(dict(**common,**endpoint_check(
                        client,federated,independent,float(source_row["ridge"]),
                        float(local_row["ridge"]))))
            print(f"{entry['encoder']} {entry['dataset']}: paired evaluation on "
                  f"client={client_id}, test={len(client.tx)} complete",flush=True)
    if {key(r) for r in rows if r["scenario"]=="federated"} != set(costs):
        raise ValueError("Evaluation did not cover the complete source grid")
    args.output.mkdir(parents=True,exist_ok=True)
    write_rows(args.output/"metrics.csv",rows)
    atomic_json(args.output/"full_dimension_checks.json",diagnostics)
    atomic_json(args.output/"evaluation.json",dict(
        evaluation_population="same first client's test set in both accuracy curves",
        populations=populations, single_client_results=str(args.single_client_results),
        original_analysis_sha256=digest(analysis),
        costs="original full-federation update timings and payloads; unchanged"))
    render(rows,args.output/"figures")
    print(f"Paired figures saved to {args.output/'figures'}",flush=True)


if __name__=="__main__":
    main()
