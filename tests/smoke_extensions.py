"""Small synthetic-image integration, including cached embeddings and resume."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
from fedrepr.data import images
from fedrepr.core import initialize,evaluate
from fedrepr.embedding_sweep import fit_candidates
from plot_all_models import atomic_json,write_rows


def main():
    root=Path(tempfile.mkdtemp(prefix="encoder-extension-smoke-"))
    cache=root/"cache";cache.mkdir()
    metadata=dict(encoder="fixture",embedding_dimension=384)
    identity=hashlib.sha256(json.dumps(metadata,sort_keys=True).encode()).hexdigest()
    def encoder(pixels):
        pixels=np.ascontiguousarray(pixels)
        h=hashlib.sha256()
        h.update(str((pixels.shape,pixels.dtype)).encode());h.update(pixels.tobytes())
        rng=np.random.default_rng(int(h.hexdigest()[:12],16))
        result=rng.normal(size=(len(pixels),384)).astype(np.float32)
        np.save(cache/f"{identity}_{h.hexdigest()}.npy",result)
        return result
    rng=np.random.default_rng(3)
    def png(array):
        handle=io.BytesIO()
        Image.fromarray(array).save(handle,format="PNG")
        return dict(bytes=handle.getvalue())
    cifar=root/"data/cifar10";cifar.mkdir(parents=True)
    for split,n in (("train",200),("test",80)):
        pq.write_table(pa.table(dict(
            img=[png(rng.integers(0,256,(32,32,3),dtype=np.uint8)) for _ in range(n)],
            label=(np.arange(n)%10).tolist())),cifar/f"{split}.parquet")
    femnist=root/"data/femnist";femnist.mkdir(parents=True)
    (femnist/"writers.json").write_text(json.dumps(dict(user_data={
        str(i):dict(x=rng.random((130,784)).tolist(),y=(np.arange(130)%62).tolist())
        for i in range(3)})))
    entries=[]
    for dataset in ("cifar10","femnist"):
        data=root/"data"/dataset
        clients,ids,transform=images(dataset,data,0,n=2,samples=50000,feature_dim=64,
            encoder=encoder,use_pca=False,cifar_validation_fraction=.10)
        folder=root/"suite/sweeps"/dataset
        folder.mkdir(parents=True)
        config=dict(encoder="dinov2",dataset=dataset,data=str(data),cache=str(cache),
                    clients=2,batch_size=32,image_size=224,encoder_metadata=metadata,
                    data_seeds=[0],init_seeds=[0],dimensions=[2,4],rounds=2,
                    learning_rate=.03,ridges=[.01],validation_every=1)
        atomic_json(folder/"config.json",config)
        atomic_json(folder/"partition_0.json",dict(ids=ids,
            sizes=[[len(c.x),len(c.vx),len(c.tx)] for c in clients]))
        np.savez(folder/"preprocessing_0.npz",**transform)
        rows=[]
        for k in [2,4]:
            basis=initialize(clients,k,np.random.default_rng(0),"cross_moments")
            best=fit_candidates(clients,basis,2,.03,[.01],__import__("torch").device("cpu"),1)
            test=evaluate(clients,best["weights"],"test",True)
            np.savez(folder/f"model_0_0_{k}.npz",basis=best["basis"],weights=best["weights"])
            rows.append(dict(data_seed=0,seed=0,k=k,validation=best["validation"],
                selected_round=best["selected_round"],ridge=best["ridge"],
                test_macro=test["macro"],test_micro=test["micro"],test_p10=test["p10"]))
        write_rows(folder/"metrics.csv",rows)
        entries.append(dict(encoder="dinov2",dataset=dataset,scenario="federated",folder=str(folder)))
    atomic_json(root/"suite/experiments.json",entries)
    command=[sys.executable,"run_encoder_extensions.py","--suite",str(root/"suite"),
        "--output",str(root/"output"),"--device","cpu","--encoders","dinov2",
        "--dimensions","2","--seeds","0","--rounds","2","--learning-rates",".001",
        "--hidden","8","--validation-every","1","--checkpoint-every","1",
        "--timing-rounds","1","--timing-warmup","0","--methods","flute-linear",
        "flute-general","deep-linear-mse","nonlinear-mse","deep-linear-ce","nonlinear-ce"]
    subprocess.run(command,check=True)
    files=list((root/"output/models").rglob("best.pt"))
    mtimes=[p.stat().st_mtime_ns for p in files]
    subprocess.run(command,check=True)
    assert mtimes==[p.stat().st_mtime_ns for p in files]
    subprocess.run([sys.executable,"plot_encoder_extensions.py","--results",str(root/"output")],check=True)
    assert (root/"output/figures/dinov2_flute_comparison.pdf").exists()
    assert (root/"output/figures/dinov2_nonlinear_comparison.pdf").exists()
    print("PASS: all six methods, both datasets, checkpoints, resume, plots",root,flush=True)


if __name__=="__main__":
    main()
