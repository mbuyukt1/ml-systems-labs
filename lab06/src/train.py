import argparse, json, time, os
from pathlib import Path
import torch, torch.nn as nn
from common import *

def build_optimizer(model,t):
    if t["optimizer"].lower()=="sgd":
        return torch.optim.SGD(model.parameters(),lr=t["learning_rate"],momentum=t.get("momentum",0.9))
    return torch.optim.Adam(model.parameters(),lr=t["learning_rate"])

def build_scheduler(opt,t,epochs):
    name=t.get("scheduler","none").lower()
    if name=="step": return torch.optim.lr_scheduler.StepLR(opt,step_size=t.get("step_size",3),gamma=t.get("gamma",0.5))
    if name=="cosine": return torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
    if name=="plateau": return torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode="min",patience=2)
    return None

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config",default="configs/config.yaml")
    ap.add_argument("--resume",action="store_true")
    ap.add_argument("--profile",action="store_true")
    args=ap.parse_args()
    cfg=load_config(args.config); seed_everything(cfg["project"]["seed"])
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader,val_loader,test_loader,data_meta=make_data(cfg)
    model=make_model(cfg).to(device); t=cfg["training"]
    optimizer=build_optimizer(model,t); scheduler=build_scheduler(optimizer,t,t["epochs"])
    start_epoch=1; best_val=0
    ckpt=Path(t["checkpoint_dir"])/"latest.pt"
    if args.resume or t.get("resume",False):
        start_epoch,best_val=load_checkpoint(t.get("resume_path",str(ckpt)),model,optimizer,scheduler,device)
    mlflow_run=None
    if cfg["logging"].get("enable_mlflow",True):
        import mlflow
        mlflow.set_tracking_uri(cfg["logging"]["mlflow_tracking_uri"])
        mlflow.set_experiment(cfg["logging"]["experiment_name"])
        mlflow_run=mlflow.start_run()
        mlflow.log_params({"seed":cfg["project"]["seed"],"batch_size":cfg["data"]["batch_size"],
                           "num_workers":cfg["data"]["num_workers"],"optimizer":t["optimizer"],
                           "scheduler":t["scheduler"],"lr":t["learning_rate"],
                           "epochs":t["epochs"],"accumulation_steps":t.get("accumulation_steps",1)})
        mlflow.log_dict(data_meta,"data_pipeline.json")
    history=[]; criterion=nn.CrossEntropyLoss(); accum=max(1,int(t.get("accumulation_steps",1)))
    profiler=None
    if args.profile or cfg.get("profiling",{}).get("enabled",False):
        prof_dir=Path(cfg["profiling"]["output_dir"]); prof_dir.mkdir(parents=True,exist_ok=True)
        profiler=torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]+([torch.profiler.ProfilerActivity.CUDA] if device.type=="cuda" else []),
            record_shapes=True,profile_memory=True,with_stack=False)
    for epoch in range(start_epoch,t["epochs"]+1):
        model.train(); start=time.perf_counter(); running=0; seen=0
        optimizer.zero_grad(set_to_none=True)
        if profiler and epoch==start_epoch: profiler.start()
        for step,(x,y) in enumerate(train_loader,1):
            x,y=x.to(device),y.to(device)
            logits=model(x); loss=criterion(logits,y)
            (loss/accum).backward()
            if step%accum==0 or step==len(train_loader): optimizer.step(); optimizer.zero_grad(set_to_none=True)
            running+=loss.item()*len(y); seen+=len(y)
            if profiler and epoch==start_epoch and step>=min(20,len(train_loader)):
                profiler.step()
                if step>=min(20,len(train_loader)): 
                    profiler.stop(); profiler=None
        train_loss=running/seen; val=evaluate(model,val_loader,device)
        if scheduler:
            if isinstance(scheduler,torch.optim.lr_scheduler.ReduceLROnPlateau): scheduler.step(val["loss"])
            else: scheduler.step()
        elapsed=time.perf_counter()-start
        row={"epoch":epoch,"train_loss":train_loss,"val_loss":val["loss"],
             "val_accuracy":val["accuracy"],"epoch_seconds":elapsed,
             "learning_rate":optimizer.param_groups[0]["lr"]}
        history.append(row); print(json.dumps(row))
        if mlflow_run:
            import mlflow
            mlflow.log_metrics({k:v for k,v in row.items() if k!="epoch"},step=epoch)
        if val["accuracy"]>best_val:
            best_val=val["accuracy"]
            torch.save(model.state_dict(),Path(t["checkpoint_dir"])/"best_model.pt")
        save_checkpoint(ckpt,model,optimizer,scheduler,epoch,best_val,cfg)
        if t.get("interrupt_after_epoch")==epoch:
            if mlflow_run:
                import mlflow; mlflow.log_param("intentional_interrupt_after_epoch",epoch); mlflow.end_run()
            raise SystemExit(f"Intentional stop after epoch {epoch}; resume with --resume")
    test=evaluate(model,test_loader,device)
    result={"environment":environment(),"data":data_meta,"history":history,"test":test,
            "best_validation_accuracy":best_val}
    Path("outputs").mkdir(exist_ok=True)
    with open("outputs/training_result.json","w") as f: json.dump(result,f,indent=2)
    if mlflow_run:
        import mlflow
        mlflow.log_metrics({"test_accuracy":test["accuracy"],"test_loss":test["loss"]})
        mlflow.log_artifact("outputs/training_result.json"); mlflow.end_run()
    if profiler:
        profiler.stop()
    print("Final test:",json.dumps(test))
if __name__=="__main__": main()
