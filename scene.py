"""TwinTable. Free bodies, force-controlled contact and two Cartesian jaw carriages.
All scene dimensions are given in millimetres and compiled into SI units.
"""
import math
import numpy as np
import mujoco as mj

TASKS = ("letters","disturbed","cube","markers","bud")
HOME = np.array([[-276,180,160,0,0,0,34],[276,180,160,0,0,0,34]],float)
BLUE,GREEN,RED,YELLOW = (35,85,230),(35,195,70),(225,48,42),(245,195,25)


def vec(v, scale=1):
    return ' '.join(str(x/scale) for x in v)


def geom(pos,size,color=190,typ='box',extra='',visual=False):
    rgb = (color,)*3 if isinstance(color,int) else color
    if visual:
        extra += ' contype="0" conaffinity="0" mass="0"'
    return (f'<geom type="{typ}" pos="{vec(pos,1000)}" size="{vec(size,1000)}"'
            f' rgba="{vec(rgb,255)} 1" {extra}/>')


def gripper(i):
    body = f'<body name="arm{i}" gravcomp="1"><inertial pos="0 0 0" mass=".13" diaginertia=".0008 .0008 .0008"/>'
    motors = ''
    for j,axis in enumerate(('1 0 0','0 1 0','0 0 1','0 0 1','0 1 0','1 0 0')):
        kind = 'slide' if j < 3 else 'hinge'
        kp,kv = (6500,65) if j<3 else (45,.42)
        body += f'<joint name="q{i}{j}" type="{kind}" axis="{axis}" armature=".001"/>'
        motors += f'<position joint="q{i}{j}" kp="{kp}" kv="{kv}"/>'
    for k,side in enumerate((-1,1)):
        name = f'p{i}{k}'
        body += f'<body name="{name}" gravcomp="1"><joint type="slide" axis="0 {side} 0" name="{name}"/>'
        body += geom((0,side*3,0),(5.5,3,6),55,extra=f'name="{name}" mass=".008" friction="2.0 .008 .0025" condim="6" priority="2"')
        body += '</body>'
        motors += f'<position joint="{name}" kp="440" kv="4" forcerange="-5 5"/>'
    return body+'</body>',motors


def ring(rad,half_h,z,color,n=24,thick=2):
    pieces = []
    for j in range(n):
        a = 2*j*math.pi/n
        pieces.append(geom(((rad+thick)*math.cos(a),(rad+thick)*math.sin(a),z),
                           (thick,(rad+thick)*math.tan(math.pi/n),half_h),color,extra=f'euler="0 0 {a}"'))
    return ''.join(pieces)


def glyph(c):
    strokes = {'J':[(0,8,7,1.5),(4,0,1.5,8),(-1,-8,6,1.5),(-6,-5,1.5,3)],
               'E':[(-5,0,1.5,9)]+[(0,y,6,1.5) for y in (-8,0,8)],
               'P':[(-5,0,1.5,9),(0,8,6,1.5),(0,0,6,1.5),(5,4,1.5,4)],
               'A':[(-6,0,1.5,9),(6,0,1.5,9),(0,0,6,1.5),(0,8,6,1.5)]}
    return ''.join(geom((x,y,11.1),(w,h,.1),250,visual=True) for x,y,w,h in strokes[c])


def model(task):
    arms, motors = zip(*(gripper(i) for i in (0,1)))
    xml = """<mujoco><compiler angle="radian"/>
      <option timestep=".0025" integrator="implicitfast" cone="elliptic" impratio="12" tolerance="1e-8"/>
      <visual><global offwidth="800" offheight="600"/><quality offsamples="0"/>
       <headlight ambient="1 1 1" diffuse="0 0 0" specular="0 0 0"/></visual>
      <default><geom solref=".006 1" solimp=".95 .99 .001" friction=".85 .004 .0003" condim="4"/></default>
      <worldbody><camera name="rgb" projection="orthographic" fovy=".48" pos="0 0 1"/>
      <camera name="show" pos=".34 -.90 .87" xyaxes=".94 .342 0 -.226 .62 .75" fovy="31"/>"""
    xml += geom((0,0,-20),(408,300,20),156,extra='name="desk"')+''.join(arms)
    if task in TASKS[:2]:
        for i,c in enumerate((BLUE,GREEN,RED,YELLOW)):
            xml += f'<body name="item{i}"><freejoint/>'+geom((0,0,0),(25,16,11),c,extra='mass=".039"')+glyph("JEPA"[i])+'</body>'
        xml += '<body name="guide" mocap="true">'
        for x in (-120,-40,40,120):
            xml += geom((x,0,.05),(27,18,.04),115,visual=True)
        xml += geom((0,-54,.1),(7,.08),(215,40,195),'cylinder',visual=True)+'</body>'
    elif task=='cube':
        xml += '<body name="item0"><freejoint/>'+geom((-10,0,0),(20,30,30),(20,185,190),extra='mass=".058"')
        xml += '<body name="face" pos=".020 0 0"><joint type="hinge" name="spin" axis="1 0 0" range="0 1.570796327" damping=".0006" frictionloss=".0015" solreflimit=".006 1"/>'
        xml += geom((0,0,0),(9.93,30,30),(245,110,20),extra='mass=".028"')
        xml += '</body></body>'
    elif task=='markers':
        for i,c in enumerate((BLUE,RED)):
            xml += f'<body name="item{i}"><freejoint/>'
            xml += geom((-32,0,0),(8,62),228,'cylinder','euler="0 1.570796327 0" mass=".014"')
            xml += geom((0,0,0),(12,9,10),c,extra='mass=".009"')+'</body>'
        xml += '<body name="cup" mocap="true">'+geom((0,0,2),(42,2),195,'cylinder',extra='name="bottom"')
        xml += ring(38,28,32,GREEN)+'</body>'
    else:
        xml += '<body name="item0"><freejoint/>'+geom((0,0,0),(12,9,9),RED,extra='mass=".011"')
        xml += geom((-25,0,0),(4,13),240,'cylinder','euler="0 1.570796327 0" mass=".004"')
        xml += geom((5,0,0),(10,8,8),225,'ellipsoid',extra='mass=".001"')+'</body>'
        xml += '<body name="case">'+geom((0,0,2.5),(34,35,2.5),208,extra='name="bottom"')
        xml += ring(10,13,18,BLUE,thick=3)
        for x in [-32,32]:
            xml += geom((x,0,30),(2,35,28),200)
        xml += geom((0,-33,30),(31,2,28),200)
        xml += '<body name="lid" pos="0 .035 .060"><joint type="hinge" name="hinge" axis="1 0 0" range="-1.571 0" damping=".0015" frictionloss=".0018" solreflimit=".006 1"/>'
        xml += geom((0,-35,0),(34,35,2),232,extra='mass=".012" name="plate"')+'</body></body>'
    return mj.MjModel.from_xml_string(xml+'</worldbody><actuator>'+''.join(motors)+'</actuator></mujoco>')


def control(a):
    return (a[:,[0,1,2,3,4,5,6,6]] * [.001,.001,.001,1,1,1,.001,.001]).ravel()


def reset(m,task,seed,shift):
    d=mj.MjData(m)
    d.qpos[:16]=d.ctrl[:]=control(HOME)
    rng=np.random.default_rng(seed)
    u=rng.uniform
    offset=np.random.default_rng([seed,12,21]).uniform
    def xy(x,y):
        p=np.array([x,y],float)
        if shift:
            a=offset(-math.pi,math.pi)
            p += offset(12,21)*np.array([math.sin(a),math.cos(a)])
        return p
    def place(i,p,z,a):
        d.joint(m.body('item'+str(i)).jntadr[0]).qpos[:]=[* (p*.001),z*.001,math.cos(a/2),0,0,math.sin(a/2)]
    if task in TASKS[:2]:
        centers=[]
        for i,j in enumerate(rng.permutation(4)):
            x,y=115*(j-1.5)+u(-9,9),u(66,126)
            p=xy(x,y)
            while any(np.linalg.norm(p-q)<60 for q in centers):
                p=xy(x,y)
            centers.append(p)
            place(i,p,11.01,u(-.45,.45))
        g=xy(u(-26,26),u(-123,-93))
        d.mocap_pos[0,:2]=g*.001
    elif task=='cube':
        place(0,xy(u(-90,90),u(-50,50)),30.01,u(-.32,.32))
    elif task=='markers':
        for i in range(2):
            place(i,xy((-1 if i==0 else 1)*u(126,192),u(38,127)),10.01,u(-.5,.5))
        g=xy(u(-40,40),u(-115,-79))
        d.mocap_pos[0,:2]=g*.001
    else:
        place(0,xy(u(-193,-70),u(-84,76)),9.01,u(-.45,.45))
        g=xy(u(72,180),u(-90,80))
        m.body('case').pos[:2]=g*.001
        d.joint('hinge').qpos[0]=-math.pi/2
    mj.mj_forward(m,d)
    mj.mj_step(m,d,nstep=80)
    return d,rng
