"""Silent TwinTable replay. Run python replay.py policy.py -o replay.mp4

An observer stores states while sim.run scores the actual policy. A separate
model copy renders them. Lighting, grid, rails, housings and annotations exist
only in the replay. Only the small dark finger pads are simulated contacts.
"""
import argparse
import copy
import os
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("LP_NUM_THREADS", "1")
import imageio_ffmpeg
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sim import run, load, TASKS

W, H, VIEW = 1280, 720, 960
FPS = 24
INK, SNOW, GRAY, HAIR = "#101a24", "#f2f6f7", "#adbdc9", "#344753"
MINT, AMBER = "#9cecc5", "#ffce77"
ARM = ("#67dafa", "#ff966d")
STEEL, SHELL = "#384a60", "#e3edf5"
I = np.eye(3)


class Replay:
    def __init__(self, policy, task, seed):
        self.task = task
        self.states, self.pushes = [], []

        def record(model, data, step):
            if not self.states:
                self.model = copy.copy(model)
                self.mocap = data.mocap_pos.copy(), data.mocap_quat.copy()
            if task == "disturbed":
                bodies = np.flatnonzero(data.xfrc_applied.any(axis=1))
                if len(bodies) and (not self.pushes or self.pushes[-1][1] != bodies[0]):
                    self.pushes.append((step-1, int(bodies[0])))
            self.states.append((step, data.qpos.copy()))

        self.result = run(policy, task, seed, hook=record)
        if not self.states:
            raise RuntimeError(f"{task}: no motion to show ({self.result['reason']})")
        m = self.model
        self.data = mj.MjData(m)
        self.data.mocap_pos[:], self.data.mocap_quat[:] = self.mocap
        m.vis.global_.offwidth, m.vis.global_.offheight = VIEW, H
        m.vis.quality.offsamples = 4
        m.vis.quality.shadowsize = 2048
        m.vis.map.shadowclip = .49
        m.geom("desk").rgba[:] = rgba("#344456")
        if task in TASKS[:2]:
            guide = m.body("guide")
            m.geom_rgba[guide.geomadr[0]:guide.geomadr[0]+4] = rgba("#536475")
        for i in range(2):
            for j in range(2):
                m.geom(f"p{i}{j}").rgba[:] = rgba("#101d28")
        self.cam = mj.MjvCamera()
        self.cam.orthographic = True
        self.set_frame(0)
        self.center = self.data.body("item0").xpos.copy()

    def set_frame(self, index):
        self.index = index
        self.step, qpos = self.states[index]
        self.data.qpos[:] = qpos
        mj.mj_forward(self.model, self.data)

    def camera(self):
        d, c = self.data, self.cam
        c.lookat[:] = [0, 0, .060]
        c.elevation, c.azimuth, self.span = -43, 73, .390
        if self.task == "cube":
            c.lookat[:] = [*self.center[:2], .089]
            c.elevation, c.azimuth, self.span = -32, 118, .245
        if self.task == "markers":
            c.lookat[:] = [-.010, .006, .092]
            c.elevation, c.azimuth, self.span = -41, 98, .465
        if self.task == "bud":
            target = d.body("case").xpos.copy()
            target[2] = .074
            start = self.center.copy()
            start[2] = .074
            # Ease into a close-up as the earpiece travels into the case.
            path = target[:2] - start[:2]
            pos = d.body("item0").xpos
            t = np.clip((pos[:2]-start[:2]) @ path / (path @ path), 0., 1.)
            t = t*t*(3-2*t)
            c.lookat[:] = .5*((1+t)*target + (1-t)*start)
            c.elevation, c.azimuth, self.span = -49, 109, (.425-.175*t)
        c.distance = self.span / (2*np.tan(np.radians(self.model.vis.global_.fovy/2)))

    def draw(self, renderer, index):
        self.set_frame(index)
        self.camera()
        renderer.update_scene(self.data, camera=self.cam)
        scene = renderer.scene
        self.gl = scene.camera[0]
        head = scene.lights[0]
        head.ambient[:] = [.48, .49, .52]
        head.diffuse[:] = [.20, .20, .20]
        scene.nlight = 2
        light = scene.lights[1]
        light.type = mj.mjtLightType.mjLIGHT_DIRECTIONAL
        light.pos[:] = [0, 0, .63]
        light.dir[:] = [.4472136, 0, -.8944272]
        light.diffuse[:] = [.48, .46, .44]
        light.specular[:] = [.10, .10, .10]
        light.castshadow = 1
        box(scene, [0, 0, -31], [1100, 1100, 4], "#1d2a39")
        for i in range(-7, 8):
            box(scene, [i*50, 0, .01], [.23, 299, .003], "#3e4e60")
        for i in range(-5, 6):
            box(scene, [0, i*50, .01], [407, .23, .003], "#3e4e60")
        for arm in range(2):
            self.housing(scene, arm)
        return Image.fromarray(renderer.render())

    def housing(self, scene, i):
        d = self.data
        body = d.body(f"arm{i}")
        R = body.xmat.reshape(3, 3)
        # Local +Z points towards the carriage. Side-mounted jaws on the cube,
        # axial jaws on the long items. Positions follow measured pad transforms.
        axis = 0
        if self.task in TASKS[:3]:
            axis = -1 if i == 0 else 1
        if self.task == "markers" or (self.task == "bud" and i == 0):
            axis = 1
        frame = R if not axis else R @ np.array([[0, 0, axis], [0, 1, 0], [-axis, 0, 0]])
        base = body.xpos*1000
        height = 36 if self.task in TASKS[:2] else 46
        rail = 47 if self.task == "cube" else 42


        def part(offset, size, color, origin=base):
            box(scene, origin + frame@offset, size, color, frame)

        for j in range(2):
            pad = d.geom(f"p{i}{j}").xpos*1000
            part([0, 0, height/2+3], [3.8, 2.4, height/2-3], SHELL, pad)
            part([0, 0, 10], [4.2, 2.8, 3.0], ARM[i], pad)
            part([0, 0, height-5], [5.5, 4, 4.8], STEEL, pad)
        part([0, 0, height], [6, rail, 4], STEEL)
        part([0, 0, height+4], [7.25, rail-.25, 2], SHELL)
        part([0, 0, height+10], [7, 13, 4], ARM[i])
        part([0, 0, height+15], [6, 11, 2], STEEL)


@lru_cache(None)
def rgba(color):
    return np.array([*(bytes.fromhex(color[1:])), 255], dtype=np.float32)/255


def box(scene, center, half_size, color, rotation=I):
    g = scene.geoms[scene.ngeom]
    scene.ngeom += 1
    mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_BOX, np.asarray(half_size)*.001,
                    np.asarray(center)*.001, rotation.ravel(), rgba(color))
    g.castshadow = 0


INFO = {
    "letters":   ("Letter sort", "Place four blocks in\nJ–E–P–A order.", 3.0),
    "disturbed": ("Recovery", "Replace both blocks\nafter external pushes.", 3.0),
    "cube":      ("Layer turn", "Lift with both jaws. Turn\nthe orange layer by 90°.", 1.25),
    "markers":   ("Marker cup", "Stand both markers\nupright in the cup.", 2.0),
    "bud":       ("Earbud case", "Seat the earbud, then\nclose the hinged lid.", 1.75),
}


@lru_cache(None)
def font(size, style):
    suffix = {"bold": "-Bold", "mono": "Mono", "regular": ""}[style]
    try:
        return ImageFont.truetype("DejaVuSans"+suffix+".ttf", size)
    except OSError:
        return ImageFont.load_default(size)


def text(draw, x, y, label, size=18, fill=SNOW, style="regular", align="l"):
    draw.text((x, y), str(label), fill, font(size, style), anchor=align+"m")


def screen(r, xyz):
    c = r.gl
    delta = np.asarray(xyz)-r.cam.lookat
    dx = np.dot(delta, np.cross(c.forward, c.up))
    dy = np.dot(delta, c.up)
    return round(VIEW/2 + dx*H/r.span), round(H/2 - dy*H/r.span)


def push_event(r):
    for count, (tick, body) in enumerate(r.pushes, 1):
        dt = r.step-tick
        if 0 <= dt < 180:
            # The hook first observes applied force on the tick AFTER it was set.
            adr = r.model.jnt_qposadr[r.model.body(body).jntadr[0]]
            start = r.states[tick-1][1][adr:adr+3]
            end = r.states[min(r.index,tick+29)][1][adr:adr+3]
            mm = np.linalg.norm(end[:2]-start[:2])*1000
            if dt >= 30 and len(r.result.get("push_mm", [])) >= count:
                mm = r.result["push_mm"][count-1]
            return count, body, start, mm
    return None


def overlay(r, im, push):
    draw = ImageDraw.Draw(im, "RGBA")
    for i, color in enumerate(ARM):
        # Screen-space trails use past gripper centers, never waypoints.
        points = [screen(r, q[i*8:i*8+3]) for _, q in
                  r.states[max(0, r.index-34):r.index+1:2]]
        for j, (p1,p2) in enumerate(zip(points,points[1:])):
            if p1 != p2:
                draw.line([p1,p2], (*bytes.fromhex(color[1:]), 7*j+18), 3)
    if push:
        count, body, start, mm = push
        pos = r.data.xpos[body]
        x, y = screen(r, pos)
        x0, y0 = screen(r, start)
        if r.step-r.pushes[count-1][0] < 95:
            draw.line((x0, y0, x, y), (*bytes.fromhex(AMBER[1:]), 180), 3)
            radius = round(.037*H/r.span)
            for angle in (25, 115, 205, 295):
                draw.arc((x-radius,y-radius,x+radius,y+radius), angle, angle+40, AMBER, 3)
    # The visible time includes the passive settling interval.
    draw.rounded_rectangle((24, 24, 255, 66), 7, (13, 24, 35, 210))
    text(draw, 38, 45, "SIM", 16, GRAY, "bold")
    text(draw, 88, 45, f"{r.step/100:05.2f} s", 18, SNOW, "mono")
    speed = speed_at(r, r.step)
    text(draw, 242, 45, "END" if r.done else f"{speed:g}×", 18,
         AMBER if speed < 1 else MINT, "bold", "r")


def measurement(r, push):
    d, t = r.data, r.task
    if push:
        count, body, start, mm = push
        letter = "JEPA"[body-r.model.body("item0").id]
        return f"PUSH {count}   /   BLOCK {letter}", f"{mm:.1f} mm", AMBER
    if t in TASKS[:2]:
        n = 0
        for i in range(4):
            b = d.body(f"item{i}")
            target = d.mocap_pos[0]+[.08*i-.12, 0, .011]
            yaw = np.degrees(np.arctan2(b.xmat[3],b.xmat[0]))
            n += int(np.linalg.norm(b.xpos-target)<.005 and abs(yaw)<5 and b.xmat[8]>.996)
        return "BLOCKS IN POSITION", f"{n} / 4", MINT
    if t == "cube":
        return "LAYER ANGLE", f"{np.degrees(d.qpos[-1]):.1f}°", MINT
    if t == "markers":
        n = sum(d.body(f"item{i}").xmat[6]>.995 for i in range(2))
        return "UPRIGHT MARKERS", f"{n} / 2", MINT
    return "LID OPENING", f"{abs(np.degrees(d.qpos[-1])):.1f}°", MINT


def verdict(r):
    res = r.result
    if not res["passed"]:
        return "FAIL", res["reason"][:23], "#ff9080"
    if r.task in TASKS[:2]:
        detail = f"Max error  {max(res['error_mm']):.2f} mm"
    elif r.task == "cube":
        detail = f"Core error  {res['error_mm']:.2f} mm"
    elif r.task == "markers":
        detail = f"Max tilt  {max(res['tilt']):.2f}°"
    else:
        detail = f"Seat error  {res['error_mm'][0]:.2f} mm"
    return "PASS", detail, MINT


def compose(r, renderer, index):
    im = r.draw(renderer, index)
    r.done = index == len(r.states)-1
    push = push_event(r)
    overlay(r, im, push)
    out = Image.new("RGB", (W,H), INK)
    out.paste(im)
    p = ImageDraw.Draw(out)
    x, right = VIEW+30, W-30
    title, goal, _ = INFO[r.task]
    for offset, color in ((0,ARM[0]),(15,ARM[1])):
        p.polygon([(x+offset,56),(x+offset+9,32),(x+offset+19,32),(x+offset+10,56)], color)
    text(p,x+48,45,"TwinTable",24,SNOW,"bold")
    text(p,right,45,f"{TASKS.index(r.task)+1:02}/05",18,GRAY,"mono","r")
    for y in (87,259,407,578):
        p.line((x,y,right,y),HAIR,1)
    text(p,x,133,title,32,SNOW,"bold")
    for i,line in enumerate(goal.splitlines()):
        text(p,x,186+i*27,line,19,GRAY)
    label, value, color = measurement(r,push)
    text(p,x,300,label,16,color,"bold")
    text(p,x,355,value,43,SNOW,"bold")
    text(p,x,446,"GRIPPER HEIGHT",16,GRAY,"bold")
    for i, name in enumerate(("Left","Right")):
        y, z = 485+47*i, 1000*r.data.qpos[8*i+2]
        text(p,x,y,name,17,ARM[i],"bold")
        p.line((x+66,y,x+167,y),HAIR,6)
        p.line((x+66,y,x+66+min(101,max(0,z*101/285)),y),ARM[i],6)
        text(p,right,y,f"{z:.0f} mm",17,SNOW,"mono","r")
    if r.done:
        status, detail, color = verdict(r)
    else:
        status, detail, color = "REPLAY", f"MuJoCo   /   Seed {r.result['seed']}", GRAY
    text(p,x,622,status,20,color,"bold")
    text(p,x,662,detail,18,SNOW)
    for j in range(len(TASKS)):
        x0, x1 = j*W//len(TASKS), (j+1)*W//len(TASKS)-3
        progress = np.clip(TASKS.index(r.task)-j+r.step/r.states[-1][0],0,1)
        p.rectangle((x0,H-5,x1,H),HAIR)
        if progress:
            p.rectangle((x0,H-5,round(x0+(x1-x0)*progress),H),MINT)
    return out


def speed_at(r, step):
    return .5 if any(-9<=step-tick<36 for tick,_ in r.pushes) else INFO[r.task][2]


def movie_indices(r):
    # No invented in-between poses. Repeat the preceding frame during the
    # unobserved final passive interval, then show the actual scored end.
    tick = 1.
    while tick < r.states[-1][0]:
        yield min(round(tick)-1, len(r.states)-2)
        tick += 100/FPS*speed_at(r,tick)
    yield len(r.states)-1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy")
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("-o","--output",type=Path,default=Path("replay.mp4"))
    parser.add_argument("--fast",action="store_true",help="disable multisample antialiasing")
    args = parser.parse_args()
    if not 0 <= args.seed <= 999999:
        parser.error("seed must be between 0 and 999999")
    if args.output.suffix.lower() != ".mp4":
        parser.error("output must have a .mp4 extension")
    movie = imageio_ffmpeg.write_frames(
        str(args.output), (W,H), fps=FPS, codec="libx264", pix_fmt_out="yuv420p",
        quality=None, output_params=["-crf","16","-threads","1","-movflags","+faststart"])
    movie.send(None)
    try:
        for task in TASKS:
            r = Replay(load(args.policy),task,args.seed)
            print(task, r.result["reason"], r.result["ticks"], "ticks", flush=True)
            if args.fast:
                r.model.vis.quality.offsamples = 0
            with mj.Renderer(r.model,H,VIEW) as renderer:
                last = -1
                for i in movie_indices(r):
                    if i != last:
                        frame = compose(r,renderer,i)
                        last = i
                    movie.send(frame.tobytes())
                for _ in range(FPS):
                    movie.send(frame.tobytes())
                if task == "cube":
                    index = min(range(len(r.states)), key=lambda j:
                                abs(r.states[j][1][-1]-np.pi/4))
                    compose(r,renderer,index).save(args.output.with_suffix(".png"))
    finally:
        movie.close()


if __name__ == "__main__":
    main()
