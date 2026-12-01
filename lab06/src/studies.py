"""Lab 6 controlled studies. Run each study separately to keep experiments manageable."""
import argparse, csv, json, time, copy
from pathlib import Path
import torch, torch.nn as nn
import matplotlib.pyplot as plt
import psutil, os
from common import *
from train import build_optimizer, build_scheduler

def one_epoch_profile(cfg):
    """Profile one epoch and report data wait, forward, backward, optimizer time."""
    seed_everything(cfg["project"]["seed"]); device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr,_,_,_=make_data(cfg); model=make_model(cfg).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=cfg["training"]["learning_rate"]); crit=nn.CrossEntropyLoss()
    totals={"data_loading_seconds":0.0,"forward_seconds":0.0,"backward_seconds":0.0,"optimizer_seconds":0.0}
    out=Path(cfg["profiling"]["output_dir"]); out.mkdir(parents=True,exist_ok=True)
    activities=[torch.profiler.ProfilerActivity.CPU]+([torch.profiler.ProfilerActivity.CUDA] if device.type=="cuda" else [])
    with torch.profiler.profile(activities=activities,record_shapes=True,profile_memory=True) as prof:
        iterator=iter(tr)
        for _ in range(len(tr)):
            t0=time.perf_counter(); x,y=next(iterator); totals["data_loading_seconds"]+=time.perf_counter()-t0
            x,y=x.to(device),y.to(device)
            opt.zero_grad(set_to_none=True)
            t0=time.perf_counter(); out_logits=model(x); loss=crit(out_logits,y)
            if device.type=="cuda": torch.cuda.synchronize()
            totals["forward_seconds"]+=time.perf_counter()-t0
            t0=time.perf_counter(); loss.backward()
            if device.type=="cuda": torch.cuda.synchronize()
            totals["backward_seconds"]+=time.perf_counter()-t0
            t0=time.perf_counter(); opt.step()
            if device.type=="cuda": torch.cuda.synchronize()
            totals["optimizer_seconds"]+=time.perf_counter()-t0
            prof.step()
    total=sum(totals.values())
    result={k:{"seconds":v,"share_pct":100*v/total} for k,v in totals.items()}
    result["total_measured_seconds"]=total
    (out/"stage_time_breakdown.json").write_text(json.dumps(result,indent=2))
    (out/"profiler_operator_summary.txt").write_text(prof.key_averages().table(sort_by="self_cpu_time_total",row_limit=30))
    prof.export_chrome_trace(str(out/"trace.json"))
    print(json.dumps(result,indent=2))
    print("Profiler trace and operator summary saved in",out)

def worker_study(cfg):
    rows=[]
    for nw in [0,1,2,4,8]:
        tr,_,_,_=make_data(cfg,workers=nw)
        start=time.perf_counter(); count=0
        for x,y in tr:
            count+=len(y)
        sec=time.perf_counter()-start
        rows.append({"num_workers":nw,"samples":count,"seconds":sec,"throughput_samples_s":count/sec})
        print(rows[-1])
    save_rows(rows,"outputs/worker_study.csv","num_workers")
    plot(rows,"num_workers","throughput_samples_s","Data-loader throughput by worker count","Workers","Samples / second","outputs/worker_study.png")

def batch_study(cfg):
    rows=[]
    for bs in [32,64,128,256,512]:
        local=copy.deepcopy(cfg); local["training"]["epochs"]=5; local["data"]["batch_size"]=bs
        seed_everything(cfg["project"]["seed"]); device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tr,va,_,_=make_data(local,batch_size=bs)
        model=make_model(local).to(device); opt=torch.optim.Adam(model.parameters(),lr=local["training"]["learning_rate"])
        crit=nn.CrossEntropyLoss(); peak=0; start=time.perf_counter()
        if device.type=="cuda": torch.cuda.reset_peak_memory_stats()
        process=psutil.Process(os.getpid()); peak_rss=process.memory_info().rss
        for ep in range(5):
            model.train()
            for x,y in tr:
                x,y=x.to(device),y.to(device); opt.zero_grad()
                loss=crit(model(x),y); loss.backward(); opt.step()
                peak_rss=max(peak_rss,process.memory_info().rss)
            if device.type=="cuda": peak=max(peak,torch.cuda.max_memory_allocated())
        sec=time.perf_counter()-start
        val=evaluate(model,va,device)
        if device.type=="cuda": peak=torch.cuda.max_memory_allocated()
        rows.append({"batch_size":bs,"epochs":5,"seconds":sec,"throughput_samples_s":len(tr.dataset)*5/sec,
                     "peak_cuda_memory_bytes":int(peak),"peak_process_rss_bytes":int(peak_rss),
                     "validation_accuracy":val["accuracy"]})
        print(rows[-1])
    save_rows(rows,"outputs/batch_size_study.csv","batch_size")
    plot(rows,"batch_size","throughput_samples_s","Batch size vs throughput","Batch size","Samples / second","outputs/batch_size_study.png")

def optimizer_scheduler_study(cfg):
    rows=[]; device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    combos=[(o,s) for o in ["adam","sgd"] for s in ["step","cosine","plateau"]]
    for opt_name,sched_name in combos:
        local=copy.deepcopy(cfg); local["training"].update({"epochs":10,"optimizer":opt_name,"scheduler":sched_name})
        seed_everything(cfg["project"]["seed"]); tr,va,_,_=make_data(local)
        model=make_model(local).to(device); opt=build_optimizer(model,local["training"])
        sch=build_scheduler(opt,local["training"],10); crit=nn.CrossEntropyLoss()
        for ep in range(10):
            model.train()
            for x,y in tr:
                x,y=x.to(device),y.to(device); opt.zero_grad()
                loss=crit(model(x),y); loss.backward(); opt.step()
            v=evaluate(model,va,device)
            if sch:
                if isinstance(sch,torch.optim.lr_scheduler.ReduceLROnPlateau): sch.step(v["loss"])
                else: sch.step()
        rows.append({"optimizer":opt_name,"scheduler":sched_name,"epochs":10,
                     "validation_accuracy":v["accuracy"],"validation_loss":v["loss"]})
        print(rows[-1])
    save_rows(rows,"outputs/optimizer_scheduler_study.csv","optimizer")

def accumulation_check(cfg):
    # Compare one controlled epoch using physical batch 256 vs batch 64 x accumulation 4.
    outputs=[]
    for bs,acc in [(256,1),(64,4)]:
        local=copy.deepcopy(cfg); local["data"]["batch_size"]=bs
        seed_everything(cfg["project"]["seed"]); device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tr,va,_,_=make_data(local,batch_size=bs)
        model=make_model(local).to(device); opt=torch.optim.SGD(model.parameters(),lr=0.01)
        crit=nn.CrossEntropyLoss(); model.train(); opt.zero_grad(set_to_none=True)
        for step,(x,y) in enumerate(tr,1):
            x,y=x.to(device),y.to(device); (crit(model(x),y)/acc).backward()
            if step%acc==0 or step==len(tr): opt.step(); opt.zero_grad(set_to_none=True)
        val=evaluate(model,va,device)
        outputs.append({"physical_batch":bs,"accumulation_steps":acc,"effective_batch":bs*acc,
                        "validation_accuracy":val["accuracy"],"validation_loss":val["loss"]})
    save_rows(outputs,"outputs/gradient_accumulation_check.csv","physical_batch")
    print(outputs)

def save_rows(rows,path,index):
    Path(path).parent.mkdir(exist_ok=True)
    with open(path,"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def plot(rows,x,y,title,xlabel,ylabel,path):
    plt.figure(figsize=(7,4)); plt.plot([r[x] for r in rows],[r[y] for r in rows],marker="o")
    plt.title(title); plt.xlabel(xlabel); plt.ylabel(ylabel); plt.grid(True,alpha=.3)
    plt.tight_layout(); plt.savefig(path,dpi=160); plt.close()

def main():
    p=argparse.ArgumentParser(); p.add_argument("study",choices=["profile","workers","batch","optimizers","accumulation"])
    p.add_argument("--config",default="configs/config.yaml"); a=p.parse_args(); cfg=load_config(a.config)
    {"profile":one_epoch_profile,"workers":worker_study,"batch":batch_study,
     "optimizers":optimizer_scheduler_study,"accumulation":accumulation_check}[a.study](cfg)
if __name__=="__main__": main()
