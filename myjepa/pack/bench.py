"""Invoke the upstream RGB evaluator in its original working directory.
Only execute reviewed code. The policy never receives the native task name.
"""
import os
import sys
import json
import runpy
from pathlib import Path
from functools import lru_cache
import numpy as np

ROOT=Path(__file__).resolve().parent
ENV=Path(os.environ.get("MYJEPA", ROOT.parent/"env"/"myjepa")).resolve()
sys.path.insert(0,str(ENV))
from rgb.sim import run
from jointed.layout import sample
from scene import TASKS

def case(task,seed,shift=False,split="test"):
    cfg=sample(task,split,seed)
    if shift:
        rng=np.random.default_rng([seed,415])
        for p in cfg["poses"]:
            a=rng.uniform(0,2*np.pi)
            p[0]+=float(.005*np.cos(a))
            p[1]+=float(.005*np.sin(a))
        if task=="cube":
            cfg["goal"][:2]=cfg["poses"][0][:2]
    return cfg

def trial(path,task,seed,shift=False,split="test",frame=None,record=None):
    cfg=case(task,seed,shift,split)
    path=Path(path).resolve()
    previous=Path.cwd()
    try:
        os.chdir(ENV)
        policy=runpy.run_path(str(path))["policy"]
        return run(cfg,frame=frame,record=record,policy=lambda _:policy())
    finally:
        os.chdir(previous)

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("policy")
    p.add_argument("--tasks",nargs="+",default=list(TASKS),choices=TASKS)
    p.add_argument("--seed",type=int,default=1)
    p.add_argument("--count",type=int,default=1)
    p.add_argument("--shift",action="store_true")
    p.add_argument("--split",default="test",choices=["train","test"])
    args=p.parse_args()
    for seed in range(args.seed,args.seed+args.count):
        for task in args.tasks:
            try:
                result=trial(args.policy,task,seed,args.shift,args.split)
            except Exception as exc:
                result=dict(ok=False,errors=[repr(exc)])
            print(json.dumps(dict(task=task,seed=seed,shift=args.shift,split=args.split,**result),allow_nan=False),flush=True)
