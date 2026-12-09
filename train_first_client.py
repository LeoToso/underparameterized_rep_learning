"""Fresh one-participant experiments using the first original client only."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from fedrepr.core import Client
from fedrepr.data import images
from fedrepr.encoders import resolve_device
from fedrepr.independent_sweep import (
    atomic_npz, fit_independent_batch, local_initializations, source_points,
)
from plot_all_models import SavedEmbeddings, atomic_json, digest, write_rows


def load_first_client(source, config, data_seed, args):
    # Reconstruct the ORIGINAL partition, not a new Dirichlet split or a
    # different writer selection made with n=1. Only raw[0] is passed to fitting.
    raw, ids = images(
        config["dataset"], Path(config["data"]), data_seed,
        n=config["clients"], samples=50000, feature_dim=64,
        encoder=SavedEmbeddings(config,args), use_pca=False,
        cifar_validation_fraction=.10, return_raw=True,
    )
    manifest = json.loads((source/f"partition_{data_seed}.json").read_text())
    if (ids != manifest["ids"] or
            [[len(c[0]),len(c[2]),len(c[4])] for c in raw] != manifest["sizes"]):
        raise ValueError("Original partition changed")
    first = raw[0]
    client_id = ids[0]
    del raw
    # Fixed common input transform, identical to the federated experiment.
    # No transform is fitted on other clients during this new experiment.
    with np.load(source/f"preprocessing_{data_seed}.npz") as transform:
        mean, scale = transform["mean"], float(transform["scale"])
    client = Client(
        (first[0]-mean)/scale,first[1],
        (first[2]-mean)/scale,first[3],
        (first[4]-mean)/scale,first[5],
    )
    return client,client_id


def train_entry(entry, args, device):
    source = Path(entry["folder"]).resolve()
    config,_ = source_points(source)
    output = args.output/"sweeps"/f"{entry['encoder']}_{entry['dataset']}"
    expected = dict(
        scenario="first-client-only", participating_clients=1,
        original_client_index=0, source=str(source),
        source_config_sha256=digest(source/"config.json"),
        source_metrics_sha256=digest(source/"metrics.csv"),
        initialization="fresh local cross-moments; no existing model checkpoint",
        validation_selection="first client's own validation only",
        frozen_encoder=config["encoder_metadata"],
    )
    settings = output/"config.json"
    if settings.exists():
        if not args.resume:
            raise ValueError(f"Output exists: {output}; add --resume")
        if json.loads(settings.read_text()) != expected:
            raise ValueError(f"Resume settings changed: {output}")
    elif output.exists() and any(output.iterdir()):
        raise ValueError(f"Nonempty output lacks configuration: {output}")
    output.mkdir(parents=True,exist_ok=True)
    atomic_json(settings,expected)
    rows=[]
    for data_seed in config["data_seeds"]:
        client=None
        manifest=json.loads((source/f"partition_{data_seed}.json").read_text())
        client_id=manifest["ids"][0]
        for seed in config["init_seeds"]:
            vectors=None
            for k in config["dimensions"]:
                checkpoint=output/f"model_{data_seed}_{seed}_{k}.npz"
                if checkpoint.exists() and args.resume:
                    with np.load(checkpoint) as saved:
                        if saved["client_ids"].tolist() != [client_id]:
                            raise ValueError("Saved first-client identity differs")
                        row=json.loads(str(saved["metrics"]))
                    rows.append(row)
                    print(f"Skipping completed {entry['encoder']} {entry['dataset']} "
                          f"client={client_id} init={seed} k={k}",flush=True)
                    continue
                if client is None:
                    client,actual_id=load_first_client(source,config,data_seed,args)
                    if actual_id!=client_id:
                        raise ValueError("First client differs")
                    print(f"{entry['encoder']} {entry['dataset']}: ONLY client "
                          f"{client_id}, train={len(client.x)} val={len(client.vx)} "
                          f"test={len(client.tx)}; no other client participates",flush=True)
                d=client.x.shape[1]
                if k<d and vectors is None:
                    vectors=local_initializations([client],seed,[0],device)
                # Exactly ONE client reaches initialization/optimization/selection.
                result=fit_independent_batch(
                    [client],vectors,k,config["rounds"],config["learning_rate"],
                    config["ridges"],device,config["validation_every"],
                )
                accuracy=float(result["test_accuracy"][0])
                row=dict(
                    encoder=entry["encoder"],dataset=entry["dataset"],
                    scenario="independent",data_seed=data_seed,seed=seed,k=k,
                    clients=1,client_id=client_id,train_examples=len(client.x),
                    validation=float(result["validation"][0]),
                    ridge=float(result["ridge"][0]),
                    selected_round=int(result["selected_round"][0]),
                    test_macro=accuracy,test_micro=accuracy,test_p10=accuracy,
                )
                basis=result.pop("basis")
                arrays=dict(**result,client_ids=np.asarray([client_id]),
                            basis_kind=np.asarray("identity" if basis is None else "local"),
                            dimension=np.asarray(d),k=np.asarray(k),
                            metrics=np.asarray(json.dumps(row)))
                if basis is not None:
                    arrays["basis"]=basis
                atomic_npz(checkpoint,**arrays)
                rows.append(row)
                write_rows(output/"metrics.csv",rows)
                print(f"{entry['encoder']} {entry['dataset']} ONE client={client_id} "
                      f"init={seed} k={k}: accuracy={accuracy:.4f}",flush=True)
    write_rows(output/"metrics.csv",rows)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite",type=Path,required=True)
    p.add_argument("--output",type=Path)
    p.add_argument("--device",default="cuda")
    p.add_argument("--cache",type=Path)
    p.add_argument("--resume",action="store_true")
    args=p.parse_args()
    args.suite=args.suite.resolve()
    args.output=(args.output or args.suite/"first-client-training").resolve()
    analysis=args.suite/"analysis/three_panel_metrics.csv"
    complete=json.loads((args.suite/"analysis/complete.json").read_text())
    if complete["metrics_sha256"]!=digest(analysis):
        raise ValueError("Federated analysis changed")
    entries=[e for e in json.loads((args.suite/"experiments.json").read_text())
             if e["scenario"]=="federated"]
    if not entries or len({(e["encoder"],e["dataset"]) for e in entries})!=len(entries):
        raise ValueError("Missing or duplicated federated source entries")
    for entry in entries:
        source_points(Path(entry["folder"]))
    settings=dict(
        experiment="train-first-client-only",suite=str(args.suite),
        entries=entries,federated_analysis_sha256=digest(analysis),
    )
    config=args.output/"config.json"
    if config.exists():
        if not args.resume:
            raise ValueError("Output exists; add --resume")
        if json.loads(config.read_text())!=settings:
            raise ValueError("First-client source settings differ")
    elif args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Nonempty output has no matching configuration")
    args.output.mkdir(parents=True,exist_ok=True)
    atomic_json(config,settings)
    device=resolve_device(args.device)
    torch.set_num_threads(4)
    rows=[]
    for entry in entries:
        rows.extend(train_entry(entry,args,device))
    write_rows(args.output/"metrics.csv",rows)
    atomic_json(args.output/"complete.json",dict(
        rows=len(rows),metrics_sha256=digest(args.output/"metrics.csv"),
        federated_analysis_sha256=digest(analysis)))
    subprocess.run([
        sys.executable,str(Path(__file__).resolve().parent/"plot_all_models.py"),
        "--suite",str(args.suite),"--single-client-results",str(args.output),
        "--plot-only",
    ],check=True)


if __name__=="__main__":
    main()
