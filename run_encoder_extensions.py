"""FLUTE and nonlinear bottleneck comparisons on the saved encoder partitions."""

import argparse
import csv
import itertools
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from benchmark_and_plot import benchmark_rounds
from fedrepr.comparison_methods import (
    AlternatingControl, evaluate_model, make_model, cpu_state,
)
from fedrepr.data import images
from fedrepr.encoders import resolve_device
from plot_all_models import SavedEmbeddings, atomic_json, digest, write_rows

METHODS = ["flute-linear","flute-general","deep-linear-mse","nonlinear-mse",
           "deep-linear-ce","nonlinear-ce"]


def save_torch(path, state):
    temporary = path.with_suffix(f".{os.getpid()}.partial")
    torch.save(state,temporary)
    os.replace(temporary,path)


def sync(device):
    if device.type=="cuda":
        torch.cuda.synchronize(device)


def state_finite(state):
    if isinstance(state,torch.Tensor):
        return bool(torch.isfinite(state).all())
    if isinstance(state,dict):
        return all(state_finite(v) for v in state.values())
    return True


def candidates(method,args,source):
    if args.learning_rates:
        rates=args.learning_rates
    else:
        rates=([.001,.003,.01] if method=="flute-linear" else
               [.01,.03,.1] if method=="flute-general" else [.0001,.0003,.001])
    ridges=source["ridges"] if method.endswith("-mse") else [source["ridges"][0]]
    return [dict(lr=lr,ridge=ridge) for lr,ridge in itertools.product(rates,ridges)]


def fit_point(clients,method,k,seed,source,args,folder):
    trials=candidates(method,args,source)
    budget=source["rounds"] if args.rounds is None else args.rounds
    settings=dict(method=method,k=k,seed=seed,rounds=budget,trials=trials,
                  hidden=args.hidden,head_steps=args.head_steps,head_lr=args.head_lr,
                  local_steps=args.local_steps,client_batch=args.client_batch,
                  init_scale=args.init_scale,source_config=args.current_source_hash)
    folder.mkdir(parents=True,exist_ok=True)
    config_path=folder/"config.json"
    if config_path.exists() and json.loads(config_path.read_text())!=settings:
        raise ValueError(f"Resume settings changed in {folder}")
    atomic_json(config_path,settings)
    done=folder/"result.json"
    if done.exists():
        row=json.loads(done.read_text())
        if row["model_sha256"]!=digest(folder/"best.pt"):
            raise ValueError("Selected model changed")
        print(f"Skipping completed {method} k={k} seed={seed}",flush=True)
        return row
    best_path=folder/"best.pt"
    best_score=-float("inf")
    if best_path.exists():
        saved=torch.load(best_path,map_location="cpu",weights_only=True)
        best_score=float(saved["validation"])
    progress=folder/"progress.json"
    trial_start=json.loads(progress.read_text())["next_trial"] if progress.exists() else 0
    history=[]
    if (folder/"history.csv").exists():
        with (folder/"history.csv").open() as f:
            history=list(csv.DictReader(f))
    kwargs=dict(hidden=args.hidden,head_steps=args.head_steps,head_lr=args.head_lr,
                local_steps=args.local_steps,client_batch=args.client_batch,
                init_scale=args.init_scale)
    for trial_index in range(trial_start,len(trials)):
        trial=trials[trial_index]
        model=make_model(method,clients,k,seed,args.device,trial["lr"],
                         ridge=trial["ridge"],**kwargs)
        start_step=0
        last_path=folder/"last.pt"
        if last_path.exists():
            saved=torch.load(last_path,map_location="cpu",weights_only=True)
            if saved["trial"]==trial_index:
                model.load(saved["state"])
                start_step=int(saved["step"])
        failed=False
        for step in range(start_step,budget+1):
            if step%args.validation_every==0 or step==budget:
                if isinstance(model,AlternatingControl) and not model.ce:
                    model.refresh_heads()
                metric=evaluate_model(model,clients,"val")
                if not np.isfinite(metric["mse"]):
                    failed=True
                    break
                history.append(dict(trial=trial_index,round=step,learning_rate=trial["lr"],
                                    ridge=trial["ridge"],validation=metric["macro"],
                                    validation_mse=metric["mse"]))
                if metric["macro"]>best_score:
                    best_score=metric["macro"]
                    save_torch(best_path,dict(state=model.state(),trial=trial_index,
                        validation=best_score,validation_mse=metric["mse"],
                        selected_round=step,parameters=trial,method=method,k=k,seed=seed,
                        architecture_kwargs=kwargs))
                write_rows(folder/"history.csv",history)
                print(f"{args.current_encoder} {source['dataset']} {method} "
                      f"k={k} seed={seed} trial={trial_index+1}/{len(trials)} "
                      f"round={step}/{budget} val={metric['macro']:.4f}",flush=True)
            if step==budget:
                break
            model.step()
            if (step+1)%args.checkpoint_every==0:
                current=model.state()
                if not state_finite(current):
                    failed=True
                    break
                save_torch(last_path,dict(trial=trial_index,step=step+1,state=current))
        if failed:
            failure=folder/f"diverged_trial_{trial_index}.json"
            atomic_json(failure,dict(trial=trial,round=step,status="nonfinite"))
            print(f"Nonfinite trial excluded: {method} {trial}",flush=True)
        atomic_json(progress,dict(next_trial=trial_index+1))
        del model
    if not best_path.exists():
        raise RuntimeError(f"All validation candidates failed for {folder}")
    saved=torch.load(best_path,map_location="cpu",weights_only=True)
    model=make_model(method,clients,k,seed,args.device,saved["parameters"]["lr"],
                     ridge=saved["parameters"]["ridge"],**kwargs)
    model.load(saved["state"])
    test=evaluate_model(model,clients,"test")
    training=evaluate_model(model,clients,"train")
    times=[]
    for step in range(args.timing_warmup+args.timing_rounds):
        sync(args.device)
        start=time.perf_counter()
        model.step()
        sync(args.device)
        if step>=args.timing_warmup:
            times.append(time.perf_counter()-start)
    with (folder/"round_times.npy").open("wb") as f:
        np.save(f,np.asarray(times))
    row=dict(method=method,k=k,seed=seed,
        validation=saved["validation"],validation_mse=saved["validation_mse"],
        selected_round=saved["selected_round"],learning_rate=saved["parameters"]["lr"],
        ridge=saved["parameters"]["ridge"],test_macro=test["macro"],test_micro=test["micro"],
        test_p10=test["p10"],test_mse=test["mse"],train_macro=training["macro"],
        train_mse=training["mse"],mean_round_seconds=float(np.mean(times)),
        communication_bytes=model.payload,model_sha256=digest(best_path),
        selection="macro validation accuracy across original clients",
        round_budget=budget)
    atomic_json(done,row)
    return row


def source_clients(folder,config,data_seed,args):
    encoder=SavedEmbeddings(config,args)
    clients,ids,transform=images(
        config["dataset"],Path(config["data"]),data_seed,n=config["clients"],
        samples=50000,feature_dim=64,encoder=encoder,use_pca=False,
        cifar_validation_fraction=.10)
    manifest=json.loads((folder/f"partition_{data_seed}.json").read_text())
    if manifest!=dict(ids=ids,sizes=[[len(c.x),len(c.vx),len(c.tx)] for c in clients]):
        raise ValueError("Original client split changed")
    with np.load(folder/f"preprocessing_{data_seed}.npz") as saved:
        if set(saved.files)!=set(transform) or any(
            not np.array_equal(saved[key],value) for key,value in transform.items()):
            raise ValueError("Original feature preprocessing changed")
    return clients


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--cache",type=Path)
    p.add_argument("--device",default="cuda")
    p.add_argument("--encoders",nargs="+",default=["dinov2","ibot","dinov3","target-vit"])
    p.add_argument("--datasets",nargs="+",choices=["cifar10","femnist"],default=["cifar10","femnist"])
    p.add_argument("--methods",nargs="+",choices=METHODS,
                   default=["flute-linear","flute-general","deep-linear-mse","nonlinear-mse"])
    p.add_argument("--dimensions",nargs="+",type=int)
    p.add_argument("--seeds",nargs="+",type=int)
    p.add_argument("--rounds",type=int)
    p.add_argument("--learning-rates",nargs="+",type=float)
    p.add_argument("--hidden",type=int,default=384)
    p.add_argument("--head-steps",type=int,default=5)
    p.add_argument("--head-lr",type=float,default=.1)
    p.add_argument("--local-steps",type=int,default=1)
    p.add_argument("--client-batch",type=int,default=16)
    p.add_argument("--init-scale",type=float,default=.01)
    p.add_argument("--validation-every",type=int,default=10)
    p.add_argument("--checkpoint-every",type=int,default=50)
    p.add_argument("--timing-rounds",type=int,default=10)
    p.add_argument("--timing-warmup",type=int,default=2)
    args=p.parse_args()
    if min(args.hidden,args.head_steps,args.local_steps,args.client_batch,
           args.validation_every,args.checkpoint_every,args.timing_rounds)<1:
        p.error("Counts/intervals must be positive")
    if args.timing_warmup<0 or args.head_lr<=0 or args.init_scale<=0:
        p.error("Use nonnegative warmup and positive step/initialization scales")
    if args.rounds is not None and args.rounds<0:
        p.error("Rounds must be nonnegative")
    if args.learning_rates and min(args.learning_rates)<=0:
        p.error("Learning rates must be positive")
    args.suite,args.output=args.suite.resolve(),args.output.resolve()
    args.device=resolve_device(args.device)
    torch.set_num_threads(4)
    entries=[e for e in json.loads((args.suite/"experiments.json").read_text())
             if e["scenario"]=="federated" and e["encoder"] in args.encoders
             and e["dataset"] in args.datasets]
    if {(e["encoder"],e["dataset"]) for e in entries} != set(itertools.product(args.encoders,args.datasets)):
        p.error("Missing/duplicated requested encoder/dataset sources")
    settings={key:str(value) if isinstance(value,(Path,torch.device)) else value
              for key,value in vars(args).items()}
    args.output.mkdir(parents=True,exist_ok=True)
    config_path=args.output/"config.json"
    if config_path.exists() and json.loads(config_path.read_text())!=settings:
        p.error("Run settings changed; use original options or a new output")
    atomic_json(config_path,settings)
    results=[]
    for entry in entries:
        folder=Path(entry["folder"])
        source=json.loads((folder/"config.json").read_text())
        args.current_encoder=entry["encoder"]
        args.current_source_hash=digest(folder/"config.json")+":"+digest(folder/"metrics.csv")
        dimensions=args.dimensions or source["dimensions"]
        seeds=args.seeds or source["init_seeds"]
        if not set(dimensions)<=set(source["dimensions"]) or not set(seeds)<=set(source["init_seeds"]):
            p.error("Requested k/seeds must occur in original sweeps")
        methods=[m for m in args.methods if m.startswith("flute") or entry["dataset"]=="femnist"]
        with (folder/"metrics.csv").open() as f:
            old_rows=list(csv.DictReader(f))
        for data_seed in source["data_seeds"]:
            clients=source_clients(folder,source,data_seed,args)
            atomic_json(args.output/f"partition_{entry['encoder']}_{entry['dataset']}_{data_seed}.json",
                        json.loads((folder/f"partition_{data_seed}.json").read_text()))
            gram=np.stack([c.x.T@c.x/len(c.x) for c in clients])
            cross=np.stack([c.x.T@c.y/len(c.x) for c in clients])
            for seed,k in itertools.product(seeds,dimensions):
                matches=[r for r in old_rows if int(r["data_seed"])==data_seed
                         and int(r["seed"])==seed and int(r["k"])==k]
                if len(matches)!=1:
                    raise ValueError("Original reference result missing or duplicated")
                reference=matches[0]
                profile=args.output/"reference_times"/f"{entry['encoder']}_{entry['dataset']}_{data_seed}_{seed}_{k}.npy"
                if profile.exists():
                    times=np.load(profile)
                else:
                    with np.load(folder/f"model_{data_seed}_{seed}_{k}.npz") as saved:
                        basis=saved["basis"]
                    times=benchmark_rounds(gram,cross,basis,float(reference["ridge"]),
                        args.device,args.timing_warmup,args.timing_rounds,source["learning_rate"])
                    profile.parent.mkdir(parents=True,exist_ok=True)
                    np.save(profile,times)
                common=dict(encoder=entry["encoder"],dataset=entry["dataset"],data_seed=data_seed,
                            clients=len(clients),train_examples=sum(len(c.x) for c in clients))
                results.append(dict(**common,method="ours",seed=seed,k=k,
                    test_macro=float(reference["test_macro"]),
                    mean_round_seconds=float(np.mean(times)),
                    communication_bytes=2*len(clients)*clients[0].x.shape[1]*k*8,
                    round_budget=source["rounds"],test_mse="",train_macro="",train_mse="",
                    validation=float(reference["validation"]),validation_mse="",
                    selected_round=int(reference["selected_round"]),learning_rate=source["learning_rate"],
                    ridge=float(reference["ridge"]),test_micro=float(reference["test_micro"]),
                    test_p10=float(reference["test_p10"]),model_sha256="",
                    selection="saved original macro-validation selection"))
                for method in methods:
                    point=args.output/"models"/entry["encoder"]/entry["dataset"]/method/f"{data_seed}_{seed}_{k}"
                    row=fit_point(clients,method,k,seed,source,args,point)
                    results.append(dict(**common,**row))
                    write_rows(args.output/"metrics.csv",results)
            del clients,gram,cross
    write_rows(args.output/"metrics.csv",results)
    atomic_json(args.output/"complete.json",dict(rows=len(results),metrics_sha256=digest(args.output/"metrics.csv")))
    from plot_encoder_extensions import plot
    plot(results,args.output/"figures")


if __name__=="__main__":
    main()
