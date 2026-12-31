"""Post-freeze public diagnosis, not part of the pass criterion. No fallback or resampling."""
from bench import *
from hashlib import sha256
if __name__=="__main__":
    src=Path(sys.argv[1]).resolve()
    control=Path(sys.argv[2]).resolve()
    source=sha256(src.read_bytes()).hexdigest()
    baseline=[json.loads(line) for line in control.read_text().splitlines()]
    os.chdir(ENV)
    for item in baseline:
        if item['shift']:continue
        assert item['sha256']==source
        task,seed=item['task'],item['seed']
        cfg=sample(task,'test',seed,stress=True)
        previous=case(task,seed,False)
        assert all(cfg[k]==previous[k] for k in ['scale','grip','sensor','lid','pushes'])
        try:
            policy=runpy.run_path(str(src))['policy']
            data=run(cfg,policy=lambda _:policy())
        except Exception as exc:
            data=dict(ok=False,errors=[repr(exc)])
        print(json.dumps(dict(task=task,seed=seed,stress=True,previous_ok=item['ok'],
                              policy=source,**data),allow_nan=False),flush=True)
