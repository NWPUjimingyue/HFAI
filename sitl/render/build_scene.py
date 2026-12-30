"""Gazebo illustration scene: textured sea, patrol ship, quadrotors with sensor
footprints, merchant, fishing boat, fast boat and a low-altitude aircraft.
Writes the SDF world and the camera projection used to overlay annotations."""
import os, json, numpy as np
from PIL import Image

D = os.path.dirname(os.path.abspath(__file__))
M = f"{D}/meshes"
W_IMG, H_IMG, HFOV = 2400, 1000, 1.0

# ---------------------------------------------------------------- sea normal map (tileable)
n = 512
u = np.arange(n) / n
X, Y = np.meshgrid(u, u)
rng = np.random.default_rng(0)
Hh = np.zeros((n, n))
for _ in range(40):
    kx, ky = rng.integers(-9, 10, 2)
    if kx == 0 and ky == 0:
        continue
    a = 1.0 / np.hypot(kx, ky) ** 1.3
    Hh += a * np.sin(2 * np.pi * (kx * X + ky * Y) + rng.uniform(0, 2 * np.pi))
gx, gy = np.gradient(Hh)
s = 3.5
N = np.stack([-gx * s, -gy * s, np.ones_like(Hh)], -1)
N /= np.linalg.norm(N, axis=-1, keepdims=True)
Image.fromarray(((N * 0.5 + 0.5) * 255).astype(np.uint8)).save(f"{D}/sea_normal.png")
alb = np.zeros((n, n, 3)); base = np.array([28, 88, 128]); hi = np.array([70, 140, 170])
t = (Hh - Hh.min()) / (Hh.max() - Hh.min())
alb = base[None, None] * (1 - t[..., None] * 0.6) + hi[None, None] * (t[..., None] * 0.6)
Image.fromarray(alb.astype(np.uint8)).save(f"{D}/sea_albedo.png")

# sea mesh with tiled UVs (one texture tile per 40 m)
S, tile = 6000.0, 90.0
with open(f"{M}/sea.obj", "w") as f:
    f.write("v %f %f 0\nv %f %f 0\nv %f %f 0\nv %f %f 0\n" % (-S, -S, S, -S, S, S, -S, S))
    f.write("vt 0 0\nvt %f 0\nvt %f %f\nvt 0 %f\n" % (2 * S / tile, 2 * S / tile, 2 * S / tile, 2 * S / tile))
    f.write("vn 0 0 1\nf 1/1/1 2/2/1 3/3/1\nf 1/1/1 3/3/1 4/4/1\n")


def mat(rgb, rough=0.6, metal=0.0, emis=None, transp=None):
    r, g, b = rgb
    e = f"<emissive>{emis[0]} {emis[1]} {emis[2]} 1</emissive>" if emis else ""
    tr = ""
    return (f"<material><ambient>{r*0.6:.3f} {g*0.6:.3f} {b*0.6:.3f} 1</ambient><diffuse>{r} {g} {b} 1</diffuse>"
            f"<specular>0.25 0.25 0.25 1</specular>{e}<pbr><metal><roughness>{rough}</roughness><metalness>{metal}</metalness></metal></pbr></material>")


def vis(name, mesh, m, scale=1.0, transp=0.0):
    return (f"<visual name='{name}'><geometry><mesh><uri>file://{M}/{mesh}.obj</uri><scale>{scale} {scale} {scale}</scale></mesh></geometry>"
            f"{m}<transparency>{transp}</transparency><cast_shadows>true</cast_shadows></visual>")


def model(name, pose, visuals):
    x, y, z, yaw = pose
    return f"<model name='{name}'><static>true</static><pose>{x} {y} {z} 0 0 {yaw}</pose><link name='l'>{''.join(visuals)}</link></model>"


GRAY = (0.62, 0.65, 0.68); DARK = (0.18, 0.19, 0.2); WHITE = (0.93, 0.94, 0.95)
ship = model("ship", (0, 0, 0, 0.35), [
    vis("h", "ship_hull", mat((0.50, 0.53, 0.57), 0.5)), vis("b", "ship_boot", mat((0.45, 0.12, 0.1))),
    vis("s", "ship_super", mat(GRAY, 0.45)), vis("d", "ship_dark", mat(DARK, 0.4)), vis("m", "ship_mast", mat((0.75, 0.77, 0.8), 0.4)),
    vis("dk", "ship_deck", mat((0.3, 0.32, 0.33), 0.8)), vis("p", "ship_pad", mat((0.25, 0.42, 0.3), 0.7))])
cargo = model("cargo", (380, 250, 0, -2.75), [
    vis("h", "cargo_hull", mat((0.12, 0.15, 0.22), 0.6)), vis("b", "cargo_bridge", mat(WHITE, 0.4)),
    vis("c1", "cont_red", mat((0.68, 0.16, 0.12), 0.7)), vis("c2", "cont_blue", mat((0.12, 0.3, 0.6), 0.7)),
    vis("c3", "cont_orange", mat((0.85, 0.45, 0.1), 0.7)), vis("c4", "cont_gray", mat((0.7, 0.72, 0.72), 0.7))])
fish = model("fish", (250, -95, 0, 2.2), [
    vis("h", "fish_hull", mat((0.75, 0.2, 0.15), 0.6), 2.2), vis("c", "fish_cabin", mat(WHITE, 0.5), 2.2),
    vis("g", "fish_gear", mat(DARK, 0.6), 2.2)])
fast = model("fast", (215, 120, 0, -0.9), [
    vis("h", "fast_hull", mat((0.2, 0.22, 0.2), 0.5), 3.2), vis("c", "fast_console", mat((0.4, 0.42, 0.4), 0.5), 3.2)])
air = model("air", (300, 105, 58, 2.75), [
    vis("b", "air_body", mat((0.85, 0.86, 0.88), 0.4), 3.2), vis("c", "air_canopy", mat((0.15, 0.2, 0.3), 0.2, 0.3), 3.2)])
SQ = 20.0
UAVS = [(105, 55, 40, 0.6), (190, -30, 47, 0.1), (75, -95, 33, 1.2)]
quads = []
for i, (x, y, z, yaw) in enumerate(UAVS):
    quads.append(model(f"quad{i}", (x, y, z, yaw), [
        vis("b", "quad_body", mat(WHITE, 0.35), SQ), vis("a", "quad_arms", mat(DARK, 0.5), SQ),
        vis("p", "quad_props", mat((0.1, 0.1, 0.1), 0.5), SQ, 0.35), vis("g", "quad_gear", mat((0.25, 0.25, 0.27), 0.5), SQ),
        vis("l", "quad_lens", mat((0.1, 0.2, 0.45), 0.1, 0.5), SQ),
        vis("r", "quad_led_r", mat((1, 0.1, 0.1), 0.3, 0, (1, 0, 0)), SQ), vis("gr", "quad_led_g", mat((0.1, 1, 0.2), 0.3, 0, (0, 1, 0)), SQ)]))
# coarse-cell grid lines on the sea (illustrative)
grid = []
for j, v in enumerate(np.arange(-200, 601, 100)):
    for k, (sx, sy, px, py) in enumerate([(1200, 0.8, 300, v), (0.8, 1200, v, 100)]):
        grid.append(f"<model name='g{j}_{k}'><static>true</static><pose>{px} {py} 0.2 0 0 0.35</pose><link name='l'><visual name='v'>"
                    f"<geometry><box><size>{sx} {sy} 0.1</size></box></geometry>{mat((0.8, 0.9, 1.0), 0.9, 0, (0.2, 0.25, 0.3))}"
                    f"<transparency>0.8</transparency><cast_shadows>false</cast_shadows></visual></link></model>")
quads += grid

cam_pos = np.array([-150.0, -165.0, 62.0]); look = np.array([150.0, 30.0, 8.0])
d = look - cam_pos
yaw = np.arctan2(d[1], d[0]); pitch = np.arctan2(-d[2], np.hypot(d[0], d[1]))
sea = (f"<model name='sea'><static>true</static><link name='l'><visual name='v'><geometry><mesh><uri>file://{M}/sea.obj</uri></mesh></geometry>"
       f"<material><ambient>0.25 0.4 0.5 1</ambient><diffuse>0.45 0.62 0.75 1</diffuse><specular>0.6 0.6 0.6 1</specular>"
       f"<pbr><metal><albedo_map>{D}/sea_albedo.png</albedo_map><normal_map>{D}/sea_normal.png</normal_map>"
       f"<roughness>0.18</roughness><metalness>0.05</metalness></metal></pbr></material><cast_shadows>false</cast_shadows></visual></link></model>")
world = f"""<?xml version="1.0" ?>
<sdf version="1.9"><world name="illus">
<physics name="p" type="ignored"><max_step_size>0.01</max_step_size><real_time_factor>0</real_time_factor></physics>
<plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
<plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"><render_engine>ogre2</render_engine></plugin>
<scene><ambient>0.55 0.6 0.66 1</ambient><background>0.72 0.82 0.92 1</background><sky></sky><shadows>true</shadows><grid>false</grid></scene>
<light type="directional" name="sun"><cast_shadows>true</cast_shadows><pose>0 0 500 0 0 0</pose>
  <diffuse>1.0 0.97 0.9 1</diffuse><specular>0.7 0.7 0.65 1</specular><direction>0.45 0.55 -0.7</direction></light>
{sea}{ship}{cargo}{fish}{fast}{air}{''.join(quads)}
<model name="cam"><static>true</static><pose>{cam_pos[0]} {cam_pos[1]} {cam_pos[2]} 0 {pitch:.5f} {yaw:.5f}</pose><link name="l">
<sensor name="cam" type="camera"><update_rate>2</update_rate><always_on>1</always_on>
<camera><horizontal_fov>{HFOV}</horizontal_fov><image><width>{W_IMG}</width><height>{H_IMG}</height><anti_aliasing>4</anti_aliasing></image>
<clip><near>1</near><far>8000</far></clip><save enabled="true"><path>{D}/frames</path></save></camera></sensor></link></model>
</world></sdf>"""
open(f"{D}/illus.sdf", "w").write(world)


def project(p):
    """World point -> image pixel (x right, y down) for the camera above."""
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    R = np.array([[cy * cp, -sy, cy * sp], [sy * cp, cy, sy * sp], [-sp, 0, cp]])   # camera->world (x fwd, y left, z up)
    q = R.T @ (np.asarray(p, float) - cam_pos)
    f = (W_IMG / 2) / np.tan(HFOV / 2)
    return (W_IMG / 2 - f * q[1] / q[0], H_IMG / 2 - f * q[2] / q[0])


pts = {"ship": (0, 0, 14), "mast": (2 * np.cos(0.35), 2 * np.sin(0.35), 36), "cargo": (380, 250, 15), "fish": (250, -95, 8),
       "fast": (215, 120, 4), "air": (300, 105, 58)}
for i, (x, y, z, _) in enumerate(UAVS):
    pts[f"uav{i}"] = (x, y, z + 3); pts[f"fp{i}"] = (x, y, 0)
json.dump({k: project(v) for k, v in pts.items()} | {"W": W_IMG, "H": H_IMG}, open(f"{D}/proj.json", "w"), indent=1)
print("scene written; yaw %.3f pitch %.3f" % (yaw, pitch))
