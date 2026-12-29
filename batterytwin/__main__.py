import argparse,json
from pathlib import Path
import numpy as np
from .data import splits
from .core import fit,predict
from .baseline import fit_ridge
from .uncertainty import calibrate,coverage

def rmse(pred,truth):
    return np.sqrt(np.mean((pred-truth)**2,axis=(0,1))).tolist()

def run(output):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    d=splits()
    params,fitinfo=fit(d["train"])
    one,onefit=fit(d["train"],True)
    candidates=[(alpha,fit_ridge(d["train"],alpha)) for alpha in (.01,1.,10.,100.)]
    alpha,ridge=min(candidates,key=lambda m:sum(np.asarray(rmse(m[1](d["validation"]),d["validation"].observed))/[.008,.20]))
    models={"two_rc":lambda batch:predict(batch,params)[:,:,:2],"one_rc":lambda batch:predict(batch,one)[:,:,:2],"ridge":ridge}
    report={"data":"synthetic RK4 reference; independently generated trajectories","splits":{k:len(v.ids) for k,v in d.items()},"params":vars(params),"fit":fitinfo,"one_rc_fit":onefit,"ridge_alpha":alpha,"metrics":{}}
    for k,model in models.items():
        hw=calibrate(model(d["calibration"]),d["calibration"].observed)
        report["metrics"][k]={}
        for split in ("id_test","ood_test"):
            batch=d[split]; pred=model(batch)
            report["metrics"][k][split]={"rmse_against_latent_truth":rmse(pred,batch.truth[:,:,:2]),"uncertainty":coverage(pred,batch.observed,hw)}
    # Input support monitoring using training range only; not a statistical guarantee.
    lo,hi=np.min(d["train"].ambient),np.max(d["train"].ambient)
    report["input_support"]={s:float(np.mean((d[s].ambient<lo)|(d[s].ambient>hi))) for s in ("id_test","ood_test")}
    report["reference_disclosure"]="Synthetic data, not cell qualification or a battery management system."
    (output/"metrics.json").write_text(json.dumps(report,indent=2)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,2,figsize=(11,6),layout="constrained")
    for col,s in enumerate(("id_test","ood_test")):
        batch=d[s]; t=np.arange(batch.current.shape[1])*batch.dt/60
        for row,label in enumerate(("Terminal voltage (V)","Cell temperature (°C)")):
            ax=axs[row,col]; ax.plot(t,batch.truth[0,:,row],"k",label="RK4 reference",lw=2)
            for name,model in models.items(): ax.plot(t,model(batch)[0,:,row],label=name,alpha=.8)
            ax.set(xlabel="Time (min)",ylabel=label,title=s.replace("_"," ")); ax.grid(alpha=.2)
            if row==0 and col==0: ax.legend(fontsize=8)
    fig.suptitle("Electrothermal model validation: nominal vs cold/aged cells")
    fig.savefig(output/"trajectories.png",dpi=140); plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for ax,s in zip(axs,("id_test","ood_test")):
        values=[report["metrics"][k][s]["uncertainty"]["trajectory"] for k in models]
        ax.bar(list(models),values,color=["#167D9A","#D18333","#637583"]); ax.axhline(.9,ls="--",color="k",label="nominal 90%"); ax.set(ylim=(0,1),title=s,ylabel="Simultaneous trajectory coverage"); ax.legend()
    fig.savefig(output/"coverage.png",dpi=140); plt.close(fig)
    return report

def main():
    parser=argparse.ArgumentParser(description="Synthetic battery digital twin validation")
    parser.add_argument("command",choices=["benchmark"]); parser.add_argument("--output",default="outputs")
    args=parser.parse_args(); run(args.output)

if __name__=="__main__":
    main()
