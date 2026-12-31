import numpy as np
from math import pi,sin,cos,hypot,atan2

def vision(img):
    r,g,b=img.astype(float).transpose(2,0,1)
    red=(r>1.6*g)&(r>2*b)
    return [(b>1.6*r)&(b>1.6*g),(g>1.6*r)&(g>1.6*b),
            red&(g<.32*r),(g>.6*r)&(r>2*b)&(g>2*b),
            (b>1.6*g)&(r>1.6*g)&(b>.55*r),(b>2*r)&(g>2*r)&(g>.7*b)&(b>.7*g),
            red&(g>.32*r)&(g<.56*r)]

def pose(m,fit=False):
    y,x=np.nonzero(m)
    x,y=x-319.5,239.5-y
    if not fit:
        return x.mean(),y.mean()
    best=np.inf
    for a in np.arange(-50,51)/90:
        c,s=cos(a),sin(a)
        u,v=c*x+s*y,c*y-s*x
        area=np.ptp(u)*np.ptp(v)
        if area<best:
            best=area
            h,k=(u.min()+u.max())/2,(v.min()+v.max())/2
            p=h*c-k*s,h*s+k*c,a
    return p

def policy():
    home=np.array([[-276,180,160,0,0,0,34],[276,180,160,0,0,0,34]],float)
    state=home.copy()
    def move(i,p,speed=2.2):
        end=state.copy()
        end[i]=p
        d=end-state
        n=12+int(max(np.linalg.norm(d[:,:3],axis=1).max()/speed,
                     abs(d[:,3:6]).max()*50,abs(d[:,6]).max()/1.8))
        for t in range(1,n+1):
            yield state+d*((1-cos(pi*t/n))/2)
        state[:]=end
        for t in range(8):
            yield end

    m=vision((yield))
    if m[5].sum()>800:
        x,y=pose(m[5])
        u,v=pose(m[6])
        a=atan2(v-y,u-x)
        def cube(z,g,r=0,q=0):
            return [[x,y,z,a,0,0,min(g,27) if r else g],
                    [u+q*cos(a),v+q*sin(a),z,a,0,r,g]]
        both=slice(None)
        for p in [cube(120,39),cube(30,39),cube(30,27),cube(130,27),
                  cube(130,27,1.59),cube(130,40,1.59),cube(130,40,1.59,100)]:
            yield from move(both,p)
        for z,g in [(30,27),(30,39),(140,39)]:
            yield from move(0,[x,y,z,a,0,0,g])
        return

    def place(i,obj,u,v,z,w,height,pitch=0):
        x,y,a=obj
        g=11 if not pitch else 10 if z>80 else 9
        op=w+10
        for h,f in [(105,op),(g,op),(g,w),(height,w)]:
            yield from move(i,[x,y,h,a,0,0,f],4.3 if h==105 else 2.2)
        for h,f in [(height,w),(z,w),(z,op),(height,op)]:
            yield from move(i,[u,v,h,0,pitch,0,f],1.8 if pitch else 2.6)

    if m[4].sum()>30:
        cx,cy=pose(m[4])
        for j in range(4):
            i=j//2
            u,v=cx-120+j*80,cy+54
            for _ in range(2):
                obj=pose(m[j],True)
                if hypot(obj[0]-u,obj[1]-v)<4:
                    break
                yield from place(i,obj,u,v,12,13,78)
                yield from move(i,[u,v-70,120,0,0,0,31])
                m=vision((yield))
            if j==1:
                yield from move(i,home[i],4.3)
        return

    if m[1].sum()>80:
        x,y=pose(m[1])
        for i,obj in enumerate(sorted([pose(m[0],True),pose(m[2],True)])):
            yield from place(i,obj,x+34*i-17,y,99,6,185,-pi/2)
            yield from move(i,home[i],4.3)
    else:
        x,y=pose(m[0])
        yield from place(0,pose(m[2],True),x,y,44,6,185,-pi/2)
        yield from move(0,home[0])
        yield from move(1,[x,y+60,146,0,0,0,2])
        for a in np.linspace(0,pi/2,12):
            yield from move(1,[x,y+44-50*sin(a),67+50*cos(a),0,0,0,2])
        yield from move(1,[x,y-6,152,0,0,0,31])
