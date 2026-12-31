"""Reproduce FLUTE Example 1's aggregation issue and test spectral initialization."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fedrepr.comparison_methods import (
    split_moment_matrix,second_moment_matrix,top_basis,flute_linear_step,
)
from plot_all_models import atomic_json,write_rows,digest


def distance(b,target):
    q=np.linalg.qr(np.asarray(b))[0]
    return float(np.sqrt(max(0.,1-float(np.linalg.norm(q.T@target)**2))))


def excess(b,theta,target):
    q=np.linalg.qr(np.asarray(b))[0]
    optimum=target@target.T@theta
    fitted=q@q.T@theta
    return float(max(0.,(np.linalg.norm(theta-fitted,"fro")**2-
                        np.linalg.norm(theta-optimum,"fro")**2)/theta.shape[1]))


def run(args):
    rows,traces=[],[]
    for seed in args.seeds:
        rng=np.random.default_rng(seed)
        u=np.linalg.qr(rng.normal(size=(args.d,args.clients)))[0]
        lambdas=3*.7**np.arange(args.clients)
        theta=u*lambdas
        target=u[:,:1]
        sigma=theta@theta.T/args.clients
        average=u.mean(axis=1,keepdims=True)
        random=np.linalg.qr(rng.normal(size=(args.d,1)))[0]
        np.savez_compressed(args.output/f"tasks_{seed}.npz",theta=theta,u=u,lambdas=lambdas)
        last={}
        for samples in args.samples:
            # Independent data for each sample-budget experiment and each client.
            generator=np.random.default_rng(np.random.SeedSequence([seed,samples,734]))
            x=generator.normal(size=(args.clients,samples,args.d))
            y=np.einsum("mnd,dm->mn",x,theta)+args.noise*generator.normal(size=(args.clients,samples))
            cross,first,second=split_moment_matrix(x,y)
            full=second_moment_matrix(x,y)
            estimators={
                "Local representation average":average,
                "Random initialization":random,
                "Classical moments":top_basis(full,1),
                "Split cross-moments (ours)":top_basis(cross,1),
            }
            gap=(lambdas[0]**2-lambdas[1]**2)/args.clients
            mu1=lambdas[0]**2/args.clients
            radius=min(.25,np.sqrt(gap/(8*mu1)))
            for name,b in estimators.items():
                angle=distance(b,target)
                tangent=angle/max(np.sqrt(max(0.,1-angle*angle)),1e-15)
                payload=(args.clients*args.d**2*8 if name=="Classical moments" else
                         2*args.clients*args.d*8 if name=="Split cross-moments (ours)" else
                         args.clients*args.d*8 if name=="Local representation average" else 0)
                rows.append(dict(seed=seed,samples=samples,method=name,
                    subspace_error=angle,excess_prediction_risk=excess(b,theta,target),
                    initialization_bytes=payload,tangent_error=tangent,
                    in_report_initial_basin=int(tangent<=radius/4)))
            last=estimators
            np.savez_compressed(args.output/f"initializer_{seed}_{samples}.npz",
                split_matrix=cross,classical_matrix=full,first=first,second=second)
        for name,b in last.items():
            b=np.linalg.qr(b)[0]
            for step in range(args.rounds+1):
                traces.append(dict(seed=seed,round=step,method=name,
                    subspace_error=distance(b,target),excess_prediction_risk=excess(b,theta,target)))
                # The repeated refit-and-average construction stays wrong.
                # It is NOT the standard FedRep alternating update.
                if name!="Local representation average":
                    gradient=-(np.eye(args.d)-b@b.T)@sigma@b
                    b=np.linalg.qr(b-args.learning_rate*gradient)[0]
        generator=np.random.default_rng(seed+555)
        b=torch.tensor(generator.normal(scale=.03,size=(args.d,1)),dtype=torch.float64)
        w=torch.tensor(generator.normal(scale=.03,size=(args.clients,1,1)),dtype=torch.float64)
        gram=np.repeat(np.eye(args.d)[None],args.clients,axis=0)
        cross=(theta.T/np.sqrt(args.clients))[:,:,None]
        for step in range(args.rounds+1):
            fitted=b.numpy()@w.numpy()[:,:,0].T*np.sqrt(args.clients)
            floor=np.linalg.norm(theta-target@target.T@theta,"fro")**2
            traces.append(dict(seed=seed,round=step,method="FLUTE linear (random)",
                subspace_error=distance(b.numpy(),target),
                excess_prediction_risk=float(max(0.,(
                    np.linalg.norm(theta-fitted,"fro")**2-floor)/args.clients))))
            b,w=flute_linear_step(b,w,gram,cross,.05,.05)
    write_rows(args.output/"initialization.csv",rows)
    write_rows(args.output/"trajectories.csv",traces)
    atomic_json(args.output/"complete.json",dict(
        initialization_sha256=digest(args.output/"initialization.csv"),
        trajectories_sha256=digest(args.output/"trajectories.csv")))


def plot(output):
    import csv
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import t
    with (output/"initialization.csv").open() as f:
        rows=list(csv.DictReader(f))
    with (output/"trajectories.csv").open() as f:
        traces=list(csv.DictReader(f))
    def summarize(values):
        v=np.asarray(values)
        return v.mean(),(t.ppf(.975,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v)) if len(v)>1 else 0.)
    fig,axes=plt.subplots(1,3,figsize=(15,4),layout="constrained")
    for method in dict.fromkeys(r["method"] for r in rows):
        selected=[r for r in rows if r["method"]==method]
        xs=sorted({int(r["samples"]) for r in selected})
        stats=[summarize([float(r["subspace_error"]) for r in selected
                          if int(r["samples"])==n]) for n in xs]
        means,widths=np.asarray(stats).T
        axes[0].plot(xs,means,"o-",markersize=3,label=method)
        axes[0].fill_between(xs,np.maximum(0,means-widths),np.minimum(1,means+widths),alpha=.15)
    for method in dict.fromkeys(r["method"] for r in traces):
        selected=[r for r in traces if r["method"]==method]
        xs=sorted({int(r["round"]) for r in selected})
        mean=[np.mean([float(r["excess_prediction_risk"]) for r in selected
                       if int(r["round"])==step]) for step in xs]
        axes[1].semilogy(xs,np.maximum(mean,1e-16),label=method)
    names=["Classical moments","Split cross-moments (ours)"]
    bytes_=[next(float(r["initialization_bytes"]) for r in rows if r["method"]==n) for n in names]
    axes[2].bar(["Classical moments","Split cross-moments"],np.asarray(bytes_)/1024,
                color=["#e07a24","#2563eb"])
    axes[0].set(xscale="log",xlabel="Initialization samples per client",ylabel="Initial subspace error")
    from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter
    samples=sorted({int(r["samples"]) for r in rows})
    axes[0].xaxis.set_major_locator(FixedLocator(samples))
    axes[0].xaxis.set_major_formatter(ScalarFormatter())
    axes[0].xaxis.set_minor_locator(NullLocator())
    axes[1].set(xlabel="Population update round",ylabel="Excess prediction risk")
    axes[2].set(ylabel="Initialization payload (KiB)")
    axes[0].legend(fontsize=7,frameon=False)
    axes[1].legend(fontsize=7,frameon=False)
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.18)
    for extension in ("png","pdf"):
        fig.savefig(output/f"example1_initialization.{extension}",dpi=220,bbox_inches="tight")
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--d",type=int,default=32)
    p.add_argument("--clients",type=int,default=8)
    p.add_argument("--samples",nargs="+",type=int,default=[32,64,128,256,512,1024,4096])
    p.add_argument("--seeds",nargs="+",type=int,default=[0,1,2,3,4])
    p.add_argument("--noise",type=float,default=.1)
    p.add_argument("--rounds",type=int,default=300)
    p.add_argument("--learning-rate",type=float,default=.5)
    p.add_argument("--plot-only",action="store_true")
    args=p.parse_args()
    if args.plot_only:
        plot(args.output)
        return
    if not 2<=args.clients<args.d or min(args.samples)<2 or args.rounds<1 or args.noise<0:
        p.error("Require 2<=clients<d, samples>=2, positive rounds, nonnegative noise")
    if args.output.exists():
        p.error("Use a new output or --plot-only")
    args.output.mkdir(parents=True)
    atomic_json(args.output/"config.json",{k:str(v) if isinstance(v,Path) else v
                                         for k,v in vars(args).items()})
    run(args)
    plot(args.output)


if __name__=="__main__":
    main()
