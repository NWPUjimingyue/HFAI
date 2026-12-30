"""Procedural meshes (OBJ) for the Gazebo illustration scene: patrol ship,
quadrotor, container ship, fishing boat, fast boat, small fixed-wing aircraft.
Each part group is a separate mesh so that SDF materials can colour it."""
import os, numpy as np, trimesh
from trimesh.creation import box, cylinder, icosphere, extrude_polygon, capsule
from shapely.geometry import Polygon

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "meshes")
os.makedirs(OUT, exist_ok=True)
T = trimesh.transformations


def mv(m, x=0, y=0, z=0):
    m = m.copy(); m.apply_translation([x, y, z]); return m


def rot(m, ax, ang):
    m = m.copy(); m.apply_transform(T.rotation_matrix(ang, {"x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1]}[ax])); return m


def hull(L, B, D, bow=0.22, stern=0.06, taper=0.82):
    """Ship hull: deck outline with a pointed bow, sides tapering towards the keel."""
    xb = L / 2 - bow * L
    deck = [(-L / 2, -B / 2 * 0.92), (-L / 2 + stern * L, -B / 2), (xb, -B / 2), (L / 2, 0), (xb, B / 2),
            (-L / 2 + stern * L, B / 2), (-L / 2, B / 2 * 0.92)]
    top = extrude_polygon(Polygon(deck), D * 0.55)
    keel = [(x * taper, y * 0.55) for x, y in deck]
    bot = extrude_polygon(Polygon(keel), D * 0.45)
    bot.apply_translation([0, 0, -D * 0.45])
    hl = trimesh.util.concatenate([top, bot])
    return trimesh.convex.convex_hull(hl.vertices) if False else hl


def save(name, parts):
    m = trimesh.util.concatenate(parts) if isinstance(parts, list) else parts
    m.fix_normals()
    txt = trimesh.exchange.obj.export_obj(m, include_normals=True, include_color=False, include_texture=False)
    txt = "\n".join(l for l in txt.splitlines() if not l.startswith(("mtllib", "usemtl")))
    open(f"{OUT}/{name}.obj", "w").write(txt + "\n")


# ---------------------------------------------------------------- patrol ship (~125 m)
L, B, D = 125.0, 15.0, 10.0
h = hull(L, B, D)
save("ship_hull", [mv(h, 0, 0, -3.0)])
save("ship_boot", [mv(box([L * 0.93, B * 1.003, 1.0]), -2, 0, -2.6)])                      # waterline stripe
sup = [mv(box([34, 12, 7]), -8, 0, 5.0), mv(box([18, 10.5, 5]), -2, 0, 11.0), mv(box([9, 9, 3.5]), 2, 0, 15.2),
       mv(box([14, 11, 5]), 26, 0, 5.0), mv(box([10, 3.2, 1.4]), 33, 0, 7.6)]                     # hangar, bridge, gun mount
save("ship_super", sup)
save("ship_dark", [mv(cylinder(radius=2.2, height=9, sections=24), -18, 0, 11.5),            # funnel
                   mv(box([3.2, 10.2, 1.0]), 3.0, 0, 13.2),                                   # bridge windows band
                   mv(rot(cylinder(radius=0.35, height=7, sections=12), "y", np.pi / 2), 39.5, 0, 7.8)])  # gun barrel
mast = [mv(cylinder(radius=0.55, height=17, sections=16), 2, 0, 25.0),
        mv(rot(cylinder(radius=0.18, height=9, sections=8), "x", np.pi / 2), 2, 0, 29.5),
        mv(box([1.2, 8.5, 0.9]), 2, 0, 34.2),                                                # radar antenna
        mv(icosphere(subdivisions=2, radius=1.6), -10, 4.5, 10.8), mv(icosphere(subdivisions=2, radius=1.6), -10, -4.5, 10.8)]
save("ship_mast", mast)
save("ship_deck", [mv(box([L * 0.72, B * 0.86, 0.15]), -6, 0, 2.55)])
save("ship_pad", [mv(cylinder(radius=6.5, height=0.2, sections=48), -48, 0, 2.7)])

# ---------------------------------------------------------------- quadrotor (unit: m, ~0.9 m span)
body = [trimesh.creation.uv_sphere(radius=0.12, count=[24, 24])]
body[0].apply_scale([1.35, 1.0, 0.55])
body.append(mv(box([0.22, 0.16, 0.06]), 0, 0, 0.055))
save("quad_body", body)
arms, motors, props, gear = [], [], [], []
for i, a in enumerate(np.deg2rad([45, 135, 225, 315])):
    r = 0.33
    arm = rot(cylinder(radius=0.016, height=r, sections=12), "y", np.pi / 2)
    arm = rot(arm, "z", a); arm.apply_translation([r / 2 * np.cos(a), r / 2 * np.sin(a), 0.0])
    arms.append(arm)
    motors.append(mv(cylinder(radius=0.035, height=0.05, sections=20), r * np.cos(a), r * np.sin(a), 0.02))
    p = mv(cylinder(radius=0.17, height=0.004, sections=40), r * np.cos(a), r * np.sin(a), 0.052)
    props.append(p)
save("quad_arms", arms + motors)
save("quad_props", props)
for s in (-1, 1):
    gear.append(mv(rot(cylinder(radius=0.008, height=0.36, sections=8), "y", np.pi / 2), 0, s * 0.11, -0.16))
    for x in (-0.08, 0.08):
        st = rot(cylinder(radius=0.007, height=0.13, sections=8), "x", s * 0.35); st.apply_translation([x, s * 0.085, -0.1]); gear.append(st)
gear.append(mv(icosphere(subdivisions=2, radius=0.045), 0.1, 0, -0.07))           # gimbal
save("quad_gear", gear)
save("quad_lens", [mv(rot(cylinder(radius=0.022, height=0.03, sections=16), "y", np.pi / 2), 0.143, 0, -0.075)])
save("quad_led_r", [mv(icosphere(subdivisions=1, radius=0.018), 0.33 * np.cos(np.pi / 4), -0.33 * np.sin(np.pi / 4), -0.01)])
save("quad_led_g", [mv(icosphere(subdivisions=1, radius=0.018), 0.33 * np.cos(np.pi / 4), 0.33 * np.sin(np.pi / 4), -0.01)])

# ---------------------------------------------------------------- container ship (~170 m)
L, B, D = 170.0, 26.0, 13.0
save("cargo_hull", [mv(hull(L, B, D, bow=0.16, stern=0.05), 0, 0, -4.0)])
save("cargo_bridge", [mv(box([12, 24, 14]), -72, 0, 9.5), mv(box([8, 30, 2]), -71, 0, 16.0)])
rng = np.random.default_rng(3)
cols = {"cont_red": [], "cont_blue": [], "cont_orange": [], "cont_gray": []}
for bay in range(10):
    for row in range(8):
        for tier in range(rng.integers(2, 5)):
            k = list(cols)[rng.integers(4)]
            cols[k].append(mv(box([11.6, 2.4, 2.5]), -52 + bay * 12.8, -9.6 + row * 2.75, 3.6 + tier * 2.6))
for k, v in cols.items():
    save(k, v)

# ---------------------------------------------------------------- fishing boat (~22 m)
L, B, D = 22.0, 6.2, 3.2
save("fish_hull", [mv(hull(L, B, D, bow=0.3, stern=0.08), 0, 0, -1.0)])
save("fish_cabin", [mv(box([6.5, 4.6, 3.0]), 3.0, 0, 2.3), mv(box([3.0, 4.0, 1.4]), 3.5, 0, 4.4)])
save("fish_gear", [mv(cylinder(radius=0.15, height=9, sections=10), -1.0, 0, 5.5),
                   mv(rot(cylinder(radius=0.1, height=8, sections=8), "y", 1.0), -4.0, 0, 6.0),
                   mv(box([4, 4.2, 1.2]), -7.0, 0, 1.4)])

# ---------------------------------------------------------------- fast boat (~11 m)
L, B, D = 11.0, 3.0, 1.6
save("fast_hull", [mv(hull(L, B, D, bow=0.35, stern=0.04), 0, 0, -0.4)])
save("fast_console", [mv(box([1.6, 1.4, 1.2]), 0.5, 0, 1.2), mv(box([1.8, 2.4, 0.6]), -3.6, 0, 0.8)])

# ---------------------------------------------------------------- small fixed-wing aircraft (~8 m span)
fus = capsule(radius=0.45, height=5.5, count=[16, 16]); fus = rot(fus, "y", np.pi / 2)
save("air_body", [fus, mv(box([1.6, 8.5, 0.12]), 0.4, 0, 0.1), mv(box([0.9, 3.0, 0.08]), -3.0, 0, 0.2),
                  mv(box([1.0, 0.08, 1.3]), -3.1, 0, 0.75)])
save("air_canopy", [mv(trimesh.creation.uv_sphere(radius=0.42, count=[14, 14]), 1.3, 0, 0.35)])
print("meshes:", sorted(os.listdir(OUT)))
