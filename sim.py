"""Headless simulator and conjunctive, contact-based scorer; no controller code."""
import math
import os
os.environ.setdefault("MUJOCO_GL","egl")
os.environ.setdefault("LP_NUM_THREADS","1")
import atexit
import argparse
import json
import runpy
import numpy as np
import mujoco as mj
from scene import TASKS, HOME, reset, control, model

LIMITS=np.array([[360,255,285,3.2,3.2,3.2,40]])
CACHE={}

def load(name):
    return runpy.run_path(str(name))['policy']

class Cell:
    def __init__(self,task):
        self.task=task
        m=self.m=model(task)
        self.rgb=mj.Renderer(m,480,640)
        atexit.register(self.rgb.close)
        self.n=4 if task in TASKS[:2] else 2 if task=='markers' else 1
        self.ids=m.body("item0").id
        self.events={}
        fingers={m.geom("p%d%d"%(a,b)).id:1<<(2*a+b) for a in (0,1) for b in (0,1)}
        for f,bit in fingers.items():
            for g,b in enumerate(m.geom_bodyid):
                if g in fingers and (fingers[g]>3)!=(bit>3):kind=-1
                elif self.ids<=b<self.ids+self.n+(task=="cube"):kind=int(b-self.ids)
                elif task=="bud" and b==m.body("lid").id:kind=-2
                elif b==0:kind=-3
                elif task=="markers" and b==m.body("cup").id:kind=-4
                else:continue
                self.events[f,g]=self.events[g,f]=(kind,bit)

    def trial(self,policy,seed,shift=False,hook=None):
        t=self.task
        letter=t in TASKS[:2]
        cube=t=='cube'
        m=self.m
        d,rng=reset(m,t,seed,shift)
        n=self.n
        sl=slice(self.ids,self.ids+n)
        p=d.xpos[sl]
        R=d.xmat[sl]
        start=p.copy()
        R0=R.copy()
        if letter:
            goal=np.array([[x,0,.011] for x in (-.12,-.04,.04,.12)])+d.mocap_pos[0]
        gain=rng.uniform(.90,1.06,3)
        lut=(np.arange(256)[:,None]*gain).clip(0,255).astype(np.uint8)
        reads=0
        step=0
        lifted=[0]*n
        arms=0
        turned=closed=withdrawn=False
        pushes={}
        seen=set()
        kicked={}
        recaptures=set()
        amp=[]
        force=None
        handoff=[]
        last=HOME.copy()
        evidence={}
        def result(reason):
            return dict(task=t,shift=bool(shift),seed=int(seed),passed=reason=="ok",reason=reason,
                        ticks=step,images=reads,lifts=lifted,hands=arms,**evidence)
        def fail(reason):
            return result(reason)
        try:
            agent=policy()
        except Exception as exc:
            return fail("policy "+repr(exc)[:140])
        observation=None
        while True:
            try:
                action=agent.send(observation)
            except StopIteration:
                break
            except Exception as exc:
                return fail("policy "+repr(exc)[:140])
            observation=None
            if action is None:
                reads+=1
                seen.update(i for i,k in pushes.items() if step-k>=50)
                if reads>18:return fail("image limit")
                self.rgb.update_scene(d,camera='rgb')
                pixels=self.rgb.render()
                for j in range(3):pixels[:,:,j]=lut[pixels[:,:,j],j]
                observation=pixels
                continue
            if step>=3600:return fail("timeout")
            try:
                a=np.asarray(action,float)
            except (TypeError,ValueError,OverflowError):
                return fail("invalid command")
            if a.shape!=(2,7) or not np.isfinite(a).all():return fail("invalid command")
            delta=a-last
            if (abs(a)>LIMITS+1e-6).any() or a[:,2].min()<5.99999 or a[:,6].min()<1.99999:
                return fail("command range")
            if ((delta[:,:3]**2).sum(1).max()>64.0001 or abs(delta[:,3:6]).max()>.12001 or
                abs(delta[:,6]).max()>4.00001):return fail("command speed")
            last=a.copy()
            d.ctrl[:]=control(a)
            mj.mj_step(m,d,nstep=4)
            step+=1
            if d.warning.number.any() or not np.isfinite(d.qpos).all():return fail("solver")
            if hook:hook(m,d,step)
            bits=[0]*(n+cube)
            for j,pair in enumerate(d.contact.geom.tolist()):
                e=self.events.get(tuple(pair))
                if e is None:continue
                idx,bit=e
                if idx==-1:return fail("inter-arm contact")
                if idx==-3:return fail("finger-table contact")
                if idx==-4:return fail("finger-cup contact")
                addr=d.contact.efc_address[j]
                if addr<0 or d.efc_force[addr]<.001:continue
                if idx==-2:
                    if bit>3:
                        if not closed and (abs(p[0,2]-.043)>.003 or R[0,6]<.995 or
                            np.linalg.norm(p[0,:2]-d.geom("bottom").xpos[:2])>=.005):
                            return fail("lid before insertion")
                        closed=True
                else:bits[idx]|=bit
            for i in range(n):
                if bits[i] in (3,12) and p[i,2]-start[i,2]>.042:
                    lifted[i]+=1
                    arms|=1 if bits[i]==3 else 2
                    if i in seen:recaptures.add(i)
                    if t=='markers' and i not in handoff:
                        if bits[i]!=(3 if i==0 else 12):return fail("wrong gripper")
                        if handoff:
                            prev=handoff[-1]
                            if (bits[prev] or abs(p[prev,2]-.098)>.003 or R[prev,6]<.995 or
                                np.linalg.norm(p[prev,:2]-d.geom("bottom").xpos[:2])>=.031):
                                return fail("simultaneous insertion")
                        handoff.append(i)
                    if t=='bud' and bits[i]!=3:return fail("wrong gripper")
            if cube and bits==[3,12] and p[0,2]-start[0,2]>.05:
                arms=3
                if .24<d.qpos[-1]<1.32:turned=True
            if cube and turned and not withdrawn:
                if p[0,2]-start[0,2]<.045 or bits[0]!=3:return fail("lowered before withdrawal")
                if not bits[1] and abs(d.qpos[-1]-math.pi/2)<.07:
                    local=R0[0].reshape(3,3).T@(d.body("arm1").xpos-p[0])
                    withdrawn=local[0]>.06 and np.linalg.norm(local[1:])<.012
            if t=='disturbed':
                if force:
                    idx,k=force
                    if step-k==4:d.xfrc_applied[self.ids+idx]=0
                    if step-k==30:
                        dist=float(np.linalg.norm(p[idx,:2]-kicked[idx])*1000)
                        amp.append(round(dist,2))
                        force=None
                elif len(kicked)<2:
                    for i in range(n):
                        if i in kicked or lifted[i]<4 or bits[i] or p[i,2]>.013:continue
                        if (np.abs(p[i,:2]-goal[i,:2])>.005).any():continue
                        if min(d.qpos[2],d.qpos[10])<.045:continue
                        kicked[i]=p[i,:2].copy()
                        pushes[i]=step
                        force=i,step
                        d.xfrc_applied[self.ids+i,:2]=[rng.uniform(-.10,.10),rng.uniform(1.13,1.24)]
                        break
        before=p.copy()
        mj.mj_step(m,d,nstep=120)
        if hook:hook(m,d,step+30)
        if d.warning.number.any() or not np.isfinite(d.qpos).all():return fail("solver")
        if min(d.qpos[2],d.qpos[10])<.10999 or min(d.qpos[[6,7,14,15]])<.02999:return fail("retract")
        if any(tuple(pair) in self.events for pair in d.contact.geom.tolist()):return fail("not released")
        evidence['xyz']=np.round(1000*p,2).tolist()
        if min(lifted)<4:return fail("no physical lift")
        if np.max(abs(d.qvel[16:]))>.08 or np.max(abs(p-before))>.002:return fail("unsettled")
        if letter:
            err=np.linalg.norm(p-goal,axis=1)*1000
            yaw=np.degrees(np.arctan2(R[:,3],R[:,0]))
            evidence.update(error_mm=np.round(err,2).tolist(),yaw=np.round(yaw,2).tolist(),push_mm=amp)
            if arms!=3:return fail("need both hands")
            if t=='disturbed' and (len(amp)!=2 or min(amp)<25 or len(recaptures)!=2):
                return fail("missing recovery")
            if max(err)>=5 or max(abs(yaw))>=5 or min(R[:,8])<.996:return fail("block pose")
        elif cube:
            err=float(np.linalg.norm(p-start)*1000)
            ang=np.degrees(d.qpos[-1])
            twist=np.degrees(np.arccos(np.clip((np.dot(R0[0],R[0])-1)/2,-1,1)))
            evidence.update(error_mm=round(err,2),angle=round(ang,3),core_deg=round(twist,2))
            if not withdrawn or abs(ang-90)>=4 or err>=6 or twist>=5:return fail("layer turn")
        else:
            xy=d.geom("bottom").xpos[:2]
            err=np.linalg.norm(p[:,:2]-xy,axis=1)*1000
            tilt=np.degrees(np.arccos(np.clip(R[:,6],-1,1)))
            evidence.update(tilt=np.round(tilt,2).tolist(),error_mm=np.round(err,2).tolist())
            seated={m.geom_bodyid[g] for pair in d.contact.geom.tolist() if m.geom("bottom").id in pair for g in pair}
            if any(i+self.ids not in seated for i in range(n)):return fail("not seated")
            if t=='markers':
                if len(handoff)!=2 or arms!=3 or max(err)>=31 or min(R[:,6])<.995:return fail("markers")
            else:
                evidence['lid']=round(float(np.degrees(d.qpos[-1])),2)
                if err[0]>=5 or R[0,6]<.995 or not closed or abs(d.qpos[-1])>math.radians(8):return fail("bud or lid")
        return result("ok")


def run(policy,task,seed,shift=False,hook=None):
    if task not in CACHE:CACHE[task]=Cell(task)
    return CACHE[task].trial(policy,seed,shift,hook)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("policy")
    ap.add_argument("--task",choices=TASKS)
    ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--n",type=int,default=1)
    ap.add_argument("--shift",action="store_true")
    a=ap.parse_args()
    pol=load(a.policy)
    for t in ([a.task] if a.task else TASKS):
        for s in range(a.seed,a.seed+a.n):
            print(json.dumps(run(pol,t,s,a.shift)),flush=True)
