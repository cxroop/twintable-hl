import numpy as n
from math import *
def policy():
 F=yield'top'
 C=F[0,0,0]<180
 B=F[0,0,0]<90
 U=C and not B
 H=[[-350,-106,184,0,34],[350,-106,184,0,34]]
 if U:H[0]=[-224,-126,160,-pi/2,34]
 A=n.array(H)*.001
 A[:,3]*=1000
 def m(i,p,z,t,g,k=55):
  a=A[i].copy()
  d=n.array([p.real,p.imag,z,t*1000,g])*.001-a
  for r in n.linspace(0,pi,k):
   A[i]=a+d*(.5-.5*cos(r))
   A[i,4]=min(.035,A[i,4])
   yield A.copy()
  for _ in range(7):yield A.copy()
 def h(i):
  x,y,*a=H[i]
  return m(i,x+y*1j,*a,42)
 def f(c,z=22):
  r,g,b=F.transpose(2,0,1)
  y,x=n.where((abs(r.astype('h')-c[0])<11)&(abs(g.astype('h')-c[1])<11)&(abs(b.astype('h')-c[2])<11))
  return (x-1023.5+1j*(575.5-y))*(710-z)/1500-55j
 R=n.angle
 e=lambda a:n.exp(a*1j)
 if U:
  y,x=n.where(F[:,700:1350].max(2)>163)
  w=(x-323.5+1j*(575.5-y))*650/1500-55j
  p=w.mean()
  t=R(-((w-p)**4).mean())/4
  a=t-pi/2
  for z,g,k in [(160,35,62),(20,35,68),(20,24,20),(90,24,60)]:
   yield from m(0,p,z,a,g,k)
  for z,g,b in [(184,35,t),(120,35,t),(120,24,t),(120,24,t+pi/2),(120,35,t+pi/2),(184,35,t+pi/2)]:
   yield from m(1,p,z,b,g,66 if abs(A[1,3]-b)>.1 or z==184 else 48 if g==35 and b==t else 23)
  for z,g,k in [(20,24,63),(20,35,23),(160,35,58)]:
   yield from m(0,p,z,a,g,k)
  return
 w=f([210,50,186],24 if B else 54)
 L=len(w)>3600
 if L:w=f([210,50,186],0)
 t=R(((w-w.mean())**2).mean())/2
 u=e(t)
 q=w.mean()+u*(-40j if L else 13j if B else 16j)
 colors=[[41,133,217],[31,176,112],[217,48,56],[247,191,25]]
 for j in range(4 if L else 2 if B else 1):
  if L:
   for l in range(3 if not j else 1):
    w=f(colors[0]) if l<2 and not j else points[j]
    p=w.mean()
    a=R(((w-p)**2).mean())/2-[1.4454,1.5708,1.0672,1.5708][j]
    if (((w-p)**3).mean()*e([-1.322,-pi,.521,-pi/2][j]*-1-3*a)).real<0:a+=pi
    a=R(e(a))
    p-=[4.45-1.74j,-3.57,-3.17+6.12j,1.18j][j]*e(a)
    i=int(p.real>0)
    if j or l==2:break
    yield from m(i,p,150,0,30,45)
    yield from m(i,p,43,0,30,42)
    yield from h(i)
    F=yield'top'
    if l:
     points=[f(k) for k in colors]
     xs=[x.mean().real for x in points]
   i=int(xs[j]>0)
   if min(xs)>=0 and xs[j]==min(xs):i=0
   if max(xs)<=0 and xs[j]==max(xs):i=1
   o=[-14j,-24j,12j,0][j]
   p+=o*e(a)
   d=q+u*((j-1.5)*79+o)
   z,g,b=11,30,15
  else:
   v=42 if B else 144
   r=f([29,188,83] if j else [236,66,38],v).mean()
   w=f([243,190,36],v)
   s=w[abs(w-r)<15].mean()
   a=R(s-r)
   p=(s+r)/2
   d=q+u*(32*j-16) if B else q+.72j*u*cos(a)
   i=int(p.real>0)
   z,g,b=33 if B else 81,14,4
  c=atan2(228*i-114-p.real,337+p.imag)
  y=atan2(228*i-114-d.real,337+d.imag)
  def score(v):
   x,z=v
   h=max(abs(x-c),abs(z-y))
   return h+.03*abs(x-z)+100*(h>3.10)
  a,r=min(((a+k*pi,t+l*pi) for k in range(-2,3) for l in range(-2,3) if (k+l)%2==0),key=score)
  a=n.clip(a,c-3.11,c+3.11)
  r=n.clip(r,y-3.11,y+3.11)
  for x,Z,T,G,K in [(p,170,a,g,95),(p,z,a,g,90),(p,z,a,b,22),(p,z+85,a,b,80),(d,z+85,r,b,150),(d,z,r,b,85),(d,z,r,g,26),(d,167,r,g,80)]:
   yield from m(i,x,Z,T,G,int(K*(.60 if L else .78 if B else 1)))
  yield from h(i)
 if B:
  for x,z in [(75,140),(75,66),(3,62),(-5,54),(-5,170)]:
   yield from m(1,q+1j*x*u,z,t,5)
