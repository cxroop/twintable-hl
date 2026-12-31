"""Rebuild only selected upstream environment files. Neither solution is checked out."""
import argparse, hashlib, json, subprocess, sys, tempfile
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
PINS={'myjepa':('HaochenZhao/myjepa','e95d4ab2b841a7b1eec80c48d42be0c1657407fc'),
      '2265':('brian-muen/2265','b1e4271737ced929d0bee74a064f362596ab4372')}
EXPECTED='8d15f5f32e47c10967297180f669a28d851c6f9787ef519d855bbd1f47c7394e'
STUB=b'def play(*args):\n    raise RuntimeError("No default controller. Supply policy explicitly.")\n'
def sha(data):return hashlib.sha256(data).hexdigest()
def main():
 p=argparse.ArgumentParser()
 p.add_argument('--cache',type=Path,help='local Git object stores, each named for its project')
 p.add_argument('--verify',action='store_true',help='read only; compare against existing env')
 p.add_argument('--only-myjepa',action='store_true')
 args=p.parse_args()
 manifest=BASE/'docs/environment.json'
 if sha(manifest.read_bytes())!=EXPECTED:raise ValueError("unexpected environment manifest")
 files=json.loads(manifest.read_bytes())['files']
 env=BASE/'env'
 if not args.verify:env.mkdir(exist_ok=False)
 with tempfile.TemporaryDirectory() as td:
  for name,(repo,rev) in PINS.items():
   if args.only_myjepa and name!='myjepa':continue
   cache=(args.cache or Path(td))/name
   if not args.cache:
    subprocess.run(['git','init','--quiet','--bare',str(cache)],check=True)
    subprocess.run(['git','-C',str(cache),'fetch','--quiet','--depth=1','--no-tags','https://github.com/'+repo+'.git',rev],check=True)
   n=0
   for key,digest in files.items():
    tag,rel=key.split('/',1)
    if tag!=name or key.endswith('.so'):continue
    if rel in ('policy.py','jointed/policy.py','rgb/policy.py'):
     raw=STUB
    else:
     raw=subprocess.check_output(['git','-C',str(cache),'show',rev+':'+rel])
     n+=1
    dest=env/key
    if sha(raw)!=digest:raise ValueError('upstream or stub hash mismatch '+key)
    if args.verify:
     if dest.read_bytes()!=raw:raise ValueError('local mismatch '+key)
    else:
     dest.parent.mkdir(exist_ok=True,parents=True)
     with dest.open('xb') as f:f.write(raw)
   print(name,rev,n,'upstream files verified')
if __name__=='__main__':main()
