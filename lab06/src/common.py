import os, random, platform, time, json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

class CompactMNISTCNN(nn.Module):
    def __init__(self, c1=16, c2=32, hidden=64):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1,c1,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(c1,c2,3,padding=1), nn.ReLU(), nn.MaxPool2d(2))
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(c2*7*7,hidden), nn.ReLU(), nn.Linear(hidden,10))
    def forward(self,x): return self.classifier(self.features(x))

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def load_config(path):
    import yaml
    with open(path,encoding="utf-8") as f: return yaml.safe_load(f)

def make_data(cfg, batch_size=None, workers=None):
    d=cfg["data"]; seed=cfg["project"]["seed"]
    raw=datasets.MNIST(d["root"],train=True,download=True,transform=transforms.ToTensor())
    g=torch.Generator().manual_seed(seed)
    perm=torch.randperm(len(raw),generator=g).tolist()
    val_n=d["validation_size"]; train_idx,val_idx=perm[val_n:],perm[:val_n]
    px=raw.data[train_idx].float()/255.0
    mean,std=float(px.mean()),float(px.std())
    tf=transforms.Compose([transforms.ToTensor(),transforms.Normalize((mean,),(std,))])
    train_all=datasets.MNIST(d["root"],train=True,download=True,transform=tf)
    test=datasets.MNIST(d["root"],train=False,download=True,transform=tf)
    train=Subset(train_all,train_idx); val=Subset(train_all,val_idx)
    bs=batch_size or d["batch_size"]; nw=d["num_workers"] if workers is None else workers
    kw={"num_workers":nw,"pin_memory":bool(d.get("pin_memory",False))}
    return (DataLoader(train,batch_size=bs,shuffle=True,**kw),
            DataLoader(val,batch_size=512,shuffle=False,**kw),
            DataLoader(test,batch_size=512,shuffle=False,**kw),
            {"train_count":len(train),"validation_count":len(val),"test_count":len(test),
             "mean":mean,"std":std,"seed":seed})

def make_model(cfg):
    m=cfg["model"]
    return CompactMNISTCNN(m["conv1_channels"],m["conv2_channels"],m["hidden_dim"])

@torch.no_grad()
def evaluate(model,loader,device):
    model.eval(); loss_fn=nn.CrossEntropyLoss()
    total=correct=0; loss_sum=0
    per_correct=[0]*10; per_total=[0]*10
    for x,y in loader:
        x,y=x.to(device),y.to(device); out=model(x)
        loss_sum+=loss_fn(out,y).item()*len(y)
        pred=out.argmax(1); correct+=(pred==y).sum().item(); total+=len(y)
        for c in range(10):
            mask=y==c; per_total[c]+=mask.sum().item()
            per_correct[c]+=(pred[mask]==y[mask]).sum().item()
    return {"loss":loss_sum/total,"accuracy":correct/total,
            "per_class_recall":[per_correct[i]/max(1,per_total[i]) for i in range(10)]}

def save_checkpoint(path,model,optimizer,scheduler,epoch,best_val,config):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    torch.save({"epoch":epoch,"model":model.state_dict(),"optimizer":optimizer.state_dict(),
                "scheduler":scheduler.state_dict() if scheduler else None,
                "best_val":best_val,"config":config,"rng_torch":torch.get_rng_state(),
                "rng_numpy":np.random.get_state(),"rng_python":random.getstate()},path)

def load_checkpoint(path,model,optimizer,scheduler,device):
    ck=torch.load(path,map_location=device,weights_only=False)
    model.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["optimizer"])
    if scheduler and ck.get("scheduler"): scheduler.load_state_dict(ck["scheduler"])
    if ck.get("rng_torch") is not None: torch.set_rng_state(ck["rng_torch"].cpu())
    if ck.get("rng_numpy") is not None: np.random.set_state(ck["rng_numpy"])
    if ck.get("rng_python") is not None: random.setstate(ck["rng_python"])
    return ck["epoch"]+1,ck.get("best_val",0.0)

def environment():
    return {"os":platform.platform(),"machine":platform.machine(),"processor":platform.processor(),
            "python":platform.python_version(),"torch":torch.__version__,
            "cuda_available":torch.cuda.is_available(),
            "device": "cuda" if torch.cuda.is_available() else "cpu"}
