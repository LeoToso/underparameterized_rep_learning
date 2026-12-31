"""Render accuracy/update-time/payload comparisons from saved extension metrics."""

import argparse
import csv
from pathlib import Path
import numpy as np
from benchmark_and_plot import interval
from plot_all_models import write_rows,digest

LABELS={"ours":"Ours (linear, MSE)","flute-linear":"FLUTE linear (MSE)",
        "flute-general":"FLUTE general (CE)",
        "deep-linear-mse":"Deep linear (MSE)","nonlinear-mse":"Nonlinear (MSE)",
        "deep-linear-ce":"Deep linear (CE)","nonlinear-ce":"Nonlinear (CE)"}
ENCODERS={"dinov2":"DINOv2","ibot":"iBOT","dinov3":"DINOv3","target-vit":"Encoder trained from scratch"}


def plot(rows,output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator
    output.mkdir(parents=True,exist_ok=True)
    summary=[]
    for encoder in dict.fromkeys(r["encoder"] for r in rows):
        for family in ("flute","nonlinear"):
            selected=[]
            for row in rows:
                if row["encoder"]!=encoder:
                    continue
                if family=="flute" and (row["method"]=="ours" or row["method"].startswith("flute")):
                    selected.append(row)
                elif family=="nonlinear" and row["dataset"]=="femnist" and (
                        row["method"]=="ours" or row["method"].startswith(("deep-linear","nonlinear"))):
                    selected.append(row)
            nonreference=[r for r in selected if r["method"]!="ours"]
            if not nonreference:
                continue
            datasets=[d for d in ("cifar10","femnist") if any(r["dataset"]==d for r in nonreference)]
            fig,axes=plt.subplots(len(datasets),3,figsize=(14,3.7*len(datasets)),
                                  squeeze=False,layout="constrained")
            methods=list(dict.fromkeys(r["method"] for r in selected))
            for i,dataset in enumerate(datasets):
                for method in methods:
                    group=[r for r in selected if r["dataset"]==dataset and r["method"]==method]
                    if not group:
                        continue
                    xs=sorted({int(r["k"]) for r in group})
                    for j,(field,scale,label) in enumerate((
                        ("test_macro",100.,"Mean client test accuracy (%)"),
                        ("mean_round_seconds",1.,"Mean update time per round (s)"),
                        ("communication_bytes",1/2**20,"Payload per round (MiB)"))):
                        stats=[]
                        for k in xs:
                            mean,width,n=interval([r for r in group if int(r["k"])==k],field)
                            stats.append((scale*mean,scale*width))
                            summary.append(dict(encoder=encoder,dataset=dataset,method=method,
                                k=k,quantity=field,mean=scale*mean,ci95_lower=scale*(mean-width),
                                ci95_upper=scale*(mean+width),independent_units=n))
                        means,widths=np.asarray(stats).T
                        ax=axes[i,j]
                        line,=ax.plot(xs,means,"o-",markersize=3,label=LABELS[method])
                        ax.fill_between(xs,means-widths,means+widths,color=line.get_color(),alpha=.15)
                        ax.set(xlabel="Representation dimension k",ylabel=label)
                        ax.spines[["top","right"]].set_visible(False)
                        ax.grid(axis="y",alpha=.18)
                        if j==0:
                            ax.set_xscale("log",base=2)
                            ticks=sorted({min(xs),max(xs)}|{v for v in (2,4,8,16,32,64,128,256)
                                                         if min(xs)<=v<=max(xs)})
                            ax.set_xticks(ticks,labels=[str(v) for v in ticks])
                            ax.xaxis.set_minor_locator(NullLocator())
                            ax.set_ylim(0,100)
                        else:
                            ax.set_ylim(bottom=0)
                axes[i,1].set_title("CIFAR" if dataset=="cifar10" else "FEMNIST")
            axes[0,0].legend(frameon=False,fontsize=8)
            fig.suptitle(ENCODERS[encoder])
            for extension in ("png","pdf"):
                fig.savefig(output/f"{encoder}_{family}_comparison.{extension}",dpi=220,bbox_inches="tight")
            plt.close(fig)
    if summary:
        write_rows(output/"confidence_intervals.csv",summary)


def main():
    import json
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,required=True)
    args=p.parse_args()
    path=args.results/"metrics.csv"
    complete=json.loads((args.results/"complete.json").read_text())
    if complete["metrics_sha256"]!=digest(path):
        raise ValueError("Results do not match completion record")
    with path.open() as f:
        rows=list(csv.DictReader(f))
    plot(rows,args.results/"figures")


if __name__=="__main__":
    main()
