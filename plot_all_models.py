"""Benchmark saved updates once; render four figures without retraining.

Each figure has CIFAR/FEMNIST rows and accuracy/time/communication columns,
with federated and pooled-single-client curves. Communication is modeled payload,
not a measured network transfer. Timing replays standardized alternating rounds.
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from benchmark_and_plot import benchmark_rounds, communication_bytes, interval


def atomic_json(path, value):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(value,indent=2))
    os.replace(temporary,path)


def write_rows(path, rows):
    temporary = path.with_suffix(".partial")
    with temporary.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary,path)


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def point_key(row):
    return (row["encoder"],row["dataset"],row["scenario"],
            int(row["data_seed"]),int(row["seed"]),int(row["k"]))


class SavedEmbeddings:
    """Read the original cached embeddings, even across PyTorch environments."""
    def __init__(self, config, args):
        self.config,self.args=config,args
        identity=json.dumps(config["encoder_metadata"],sort_keys=True)
        self.identity=hashlib.sha256(identity.encode()).hexdigest()
        self.fallback=None

    def __call__(self, pixels):
        pixels=np.ascontiguousarray(pixels)
        h=hashlib.sha256()
        h.update(str((pixels.shape,pixels.dtype)).encode())
        h.update(pixels.tobytes())
        name=f"{self.identity}_{h.hexdigest()}.npy"
        for cache in (Path(self.config["cache"]),self.args.cache):
            if cache is not None and (cache/name).is_file():
                result=np.load(cache/name)
                if result.shape!=(len(pixels),384):
                    raise ValueError("Original cached embedding has invalid shape")
                return result
        from fedrepr.encoders import FrozenEncoder
        if self.fallback is None:
            c=self.config
            self.fallback=FrozenEncoder(c["encoder"],
                self.args.cache or Path(c["cache"]),c.get("checkpoint"),
                c.get("dinov3_repo"),self.args.device,c["batch_size"],c["image_size"])
            if self.fallback.metadata!=c["encoder_metadata"]:
                raise ValueError(
                    "Original embeddings missing and encoder environment differs. "
                    "Restore the original cache or rerun this sweep in the current environment.")
        return self.fallback(pixels)


def render(rows, output, federated_only=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels={"dinov2":"DINOv2","ibot":"iBOT","dinov3":"DINOv3",
            "target-vit":"Encoder trained from scratch"}
    output.mkdir(parents=True,exist_ok=True)
    summary=[]
    for encoder in dict.fromkeys(r["encoder"] for r in rows):
        baseline = ("independent" if any(
            r["encoder"] == encoder and r["scenario"] == "independent" for r in rows
        ) else "pooled")
        fig,axes=plt.subplots(2,3,figsize=(14,7),layout="constrained")
        for i,dataset in enumerate(("cifar10","femnist")):
            scenarios = [("federated","#2563eb","-")]
            if not federated_only:
                scenarios.append((baseline,"#e07a24","--"))
            for scenario,color,style in scenarios:
                selected=[r for r in rows if r["encoder"]==encoder and
                          r["dataset"]==dataset and r["scenario"]==scenario]
                if not selected:
                    raise ValueError(f"Missing {encoder}/{dataset}/{scenario}")
                ks=sorted({int(r["k"]) for r in selected})
                for j,(field,scale,ylabel) in enumerate((
                    ("test_macro",100.,"Mean client test accuracy (%)"),
                    ("mean_round_seconds",1.,"Mean update time per round (s)"),
                    ("communication_bytes",1./2**20,"Payload per round (MiB)"))):
                    if scenario == "independent" and field != "test_macro":
                        continue
                    means,widths=[],[]
                    for k in ks:
                        group=[r for r in selected if int(r["k"])==k]
                        mean,half,n=interval(group,field)
                        means.append(scale*mean); widths.append(scale*half)
                        summary.append(dict(encoder=encoder,dataset=dataset,
                            scenario=scenario,k=k,quantity=field,mean=scale*mean,
                            ci95_lower=scale*(mean-half),ci95_upper=scale*(mean+half),
                            independent_units=n))
                    means,widths=np.asarray(means),np.asarray(widths)
                    # Keep both scenarios in the CSV; show single-client accuracy only.
                    if field != "test_macro" and scenario != "federated":
                        continue
                    ax=axes[i,j]
                    ax.plot(ks,means,style,marker="o",markersize=3,color=color,
                            label=("Federated" if scenario=="federated" else
                                   "Single client" if scenario=="independent" else
                                   "Centralized (all data)"))
                    ax.fill_between(ks,means-widths,means+widths,color=color,alpha=.18)
                    ax.set(xlabel="Representation dimension k",ylabel=ylabel)
                    if field == "test_macro":
                        from matplotlib.ticker import NullLocator
                        ax.set_xscale("log", base=2)
                        ticks = sorted({min(ks), max(ks)} | {
                            k for k in (2, 4, 8, 16, 32, 64, 128, 256)
                            if min(ks) <= k <= max(ks)
                        })
                        ax.set_xticks(ticks, labels=[str(k) for k in ticks])
                        ax.xaxis.set_minor_locator(NullLocator())
                    ax.spines[["top","right"]].set_visible(False)
                    ax.grid(axis="y",alpha=.18)
                    if j>0:
                        ax.set_ylim(bottom=0)
            axes[i,1].set_title("CIFAR" if dataset=="cifar10" else "FEMNIST")
        axes[0,0].legend(frameon=False,fontsize=9)
        fig.suptitle(labels.get(encoder,encoder))
        for extension in ("png","pdf"):
            fig.savefig(output/f"{encoder}_three_panels.{extension}",
                        dpi=220,bbox_inches="tight")
        plt.close(fig)
    write_rows(output/"confidence_intervals.csv",summary)


def measure_entry(entry,args,device,rows,completed,destination):
    from fedrepr.data import images
    from fedrepr.embedding_sweep import pool_clients
    folder=Path(entry["folder"])
    config=json.loads((folder/"config.json").read_text())
    with (folder/"metrics.csv").open() as f:
        metrics=list(csv.DictReader(f))
    expected={(d,s,k) for d in config["data_seeds"] for s in config["init_seeds"]
              for k in config["dimensions"]}
    keys=[(int(r["data_seed"]),int(r["seed"]),int(r["k"])) for r in metrics]
    if len(keys)!=len(set(keys)) or set(keys)!=expected:
        raise ValueError(f"Incomplete or duplicated results in {folder}")
    if bool(config.get("pooled",False)) != (entry["scenario"]=="pooled"):
        raise ValueError(f"Scenario differs in {folder}")
    source_hash=digest(folder/"metrics.csv")
    for row in metrics:
        key=(entry["encoder"],entry["dataset"],entry["scenario"],
             int(row["data_seed"]),int(row["seed"]),int(row["k"]))
        if key in completed:
            saved=next(r for r in rows if point_key(r)==key)
            model=folder/f"model_{key[3]}_{key[4]}_{key[5]}.npz"
            if saved["metrics_sha256"]!=source_hash or saved["model_sha256"]!=digest(model):
                raise ValueError(f"Saved source changed: {model}")
    pending=[r for r in metrics if (
        entry["encoder"],entry["dataset"],entry["scenario"],
        int(r["data_seed"]),int(r["seed"]),int(r["k"])) not in completed]
    if not pending:
        print(f"Timing already complete: {entry['encoder']} {entry['dataset']} {entry['scenario']}",flush=True)
        return
    encoder=SavedEmbeddings(config,args)
    checkpoint=config.get("checkpoint")
    if checkpoint and digest(Path(checkpoint))!=config["encoder_metadata"]["checkpoint_sha256"]:
        raise ValueError("Encoder checksum differs from original sweep")
    for data_seed in config["data_seeds"]:
        group=[r for r in pending if int(r["data_seed"])==data_seed]
        if not group:
            continue
        clients,ids,transform=images(entry["dataset"],Path(config["data"]),data_seed,
            n=config["clients"],samples=50000,feature_dim=64,encoder=encoder,
            use_pca=False,cifar_validation_fraction=.10)
        manifest=json.loads((folder/f"partition_{data_seed}.json").read_text())
        if manifest!=dict(ids=ids,sizes=[[len(c.x),len(c.vx),len(c.tx)] for c in clients]):
            raise ValueError("Original client partition changed")
        with np.load(folder/f"preprocessing_{data_seed}.npz") as saved:
            if set(saved.files)!=set(transform) or any(
                not np.array_equal(saved[key],value) for key,value in transform.items()):
                raise ValueError("Original preprocessing changed")
        if config.get("pooled",False):
            clients=pool_clients(clients)
        gram=np.stack([c.x.T@c.x/len(c.x) for c in clients])
        cross=np.stack([c.x.T@c.y/len(c.x) for c in clients])
        for index in np.random.default_rng(0).permutation(len(group)):
            source=group[index]
            seed,k=int(source["seed"]),int(source["k"])
            model=folder/f"model_{data_seed}_{seed}_{k}.npz"
            with np.load(model) as saved:
                basis=saved["basis"]
            times=benchmark_rounds(gram,cross,basis,float(source["ridge"]),device,
                                  args.warmup,args.rounds,config.get("learning_rate",.03))
            stem=f"{entry['encoder']}_{entry['dataset']}_{entry['scenario']}_{data_seed}_{seed}_{k}"
            temporary=destination/"round_samples"/f"{stem}.partial"
            with temporary.open("wb") as f:
                np.save(f,times)
            os.replace(temporary,destination/"round_samples"/f"{stem}.npy")
            rows.append(dict(encoder=entry["encoder"],dataset=entry["dataset"],
                scenario=entry["scenario"],data_seed=data_seed,seed=seed,k=k,
                test_macro=float(source["test_macro"]),mean_round_seconds=float(times.mean()),
                communication_bytes=0 if config.get("pooled",False) else
                    communication_bytes(len(clients),basis.shape[0],k,args.payload_bytes),
                clients=len(clients),d=basis.shape[0],measured_rounds=args.rounds,
                warmup_rounds=args.warmup,bytes_per_scalar=args.payload_bytes,
                timing_kind="saved_checkpoint_update_replay",
                model_sha256=digest(model),metrics_sha256=source_hash,
                source_folder=str(folder)))
            completed.add(point_key(rows[-1]))
            write_rows(destination/"three_panel_metrics.csv",rows)
            print(f"{stem}: {times.mean():.5f} s/round",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite",type=Path,required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--cache",type=Path,
                   help="External cache for any missing embeddings; original caches are read first")
    p.add_argument("--rounds",type=int,default=10)
    p.add_argument("--warmup",type=int,default=2)
    p.add_argument("--payload-bytes",type=int,choices=[4,8],default=8)
    p.add_argument("--plot-only",action="store_true")
    p.add_argument("--federated-only",action="store_true",
                   help="Plot saved original client-average federated results only")
    p.add_argument("--single-client-results", type=Path,
                   help="Corrected independent-client results; replaces centralized accuracy")
    args=p.parse_args()
    if args.federated_only and (not args.plot_only or args.single_client_results is not None):
        p.error("--federated-only requires --plot-only without --single-client-results")
    destination=args.suite/"analysis"
    metrics=destination/"three_panel_metrics.csv"
    if args.plot_only:
        with metrics.open() as f:
            rows=list(csv.DictReader(f))
        complete=json.loads((destination/"complete.json").read_text())
        if complete["metrics_sha256"]!=digest(metrics):
            raise ValueError("Analysis CSV differs from completion record")
        figure_output = destination/"figures"
        if args.single_client_results is not None:
            root = args.single_client_results
            local_metrics = root/"metrics.csv"
            local_complete = json.loads((root/"complete.json").read_text())
            if local_complete["metrics_sha256"] != digest(local_metrics):
                raise ValueError("Independent-client result CSV changed")
            if local_complete["federated_analysis_sha256"] != digest(metrics):
                raise ValueError("Federated analysis differs from independent-client source")
            rows = [r for r in rows if r["scenario"] == "federated"]
            with local_metrics.open() as f:
                independent = list(csv.DictReader(f))
            key = lambda r: (r["encoder"], r["dataset"], int(r["data_seed"]),
                             int(r["seed"]), int(r["k"]))
            expected = {key(r) for r in rows}
            local_keys = [key(r) for r in independent]
            if (len(local_keys) != len(set(local_keys)) or set(local_keys) != expected
                    or any(r["scenario"] != "independent" for r in independent)):
                raise ValueError("Independent-client grid differs from federated analysis")
            rows.extend(independent)
            figure_output = root/"figures"
        if args.federated_only:
            rows = [r for r in rows if r["scenario"] == "federated"]
            figure_output = destination/"figures_federated"
        render(rows,figure_output,federated_only=args.federated_only)
        return
    if args.single_client_results is not None:
        p.error("--single-client-results requires --plot-only")
    if args.rounds<1 or args.warmup<0:
        p.error("Require positive rounds, nonnegative warmup")
    from fedrepr.encoders import resolve_device
    device=resolve_device(args.device)
    torch.set_num_threads(4)
    entries=json.loads((args.suite/"experiments.json").read_text())
    settings=dict(rounds=args.rounds,warmup=args.warmup,payload_bytes=args.payload_bytes,
        cache=str(args.cache) if args.cache else None,
        torch_version=str(torch.__version__),device=str(device),
        hardware=torch.cuda.get_device_name(device) if device.type=="cuda" else "CPU",
        entries=entries)
    destination.mkdir(parents=True,exist_ok=True)
    (destination/"round_samples").mkdir(exist_ok=True)
    config=destination/"timing_config.json"
    if config.exists() and json.loads(config.read_text())!=settings:
        raise ValueError("Timing settings/hardware differ; use a new suite output")
    atomic_json(config,settings)
    rows=[]
    if metrics.exists():
        with metrics.open() as f:
            rows=list(csv.DictReader(f))
    completed={point_key(r) for r in rows}
    if len(completed)!=len(rows):
        raise ValueError("Duplicate timing rows")
    for entry in entries:
        measure_entry(entry,args,device,rows,completed,destination)
        if device.type=="cuda":
            torch.cuda.empty_cache()
    write_rows(metrics,rows)
    atomic_json(destination/"complete.json",dict(rows=len(rows),metrics_sha256=digest(metrics)))
    render(rows,destination/"figures")


if __name__=="__main__":
    main()

