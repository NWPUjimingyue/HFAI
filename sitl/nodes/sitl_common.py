"""Shared configuration and message codecs for the ROS 2 / Gazebo SITL experiment.

Every inter-platform message is a std_msgs/UInt8MultiArray carrying a packed
binary payload, so that the bytes measured on the DDS wire are the bytes an
embedded data link would carry.
"""
import os, sys, struct, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # parent of the hfai package
from hfai import core, sim, runner                                     # noqa: E402
from hfai.worlds import AISTruth, ais_model                          # noqa: E402
_psi, MU_AIS = ais_model()
PSI_ALPHA = 50 * _psi + 0.01                   # ship and UAV model of the AIS-driven world (as in the Python runs)
PSI_MODEL = PSI_ALPHA / PSI_ALPHA.sum(0, keepdims=True)
T0 = 20.0          # stabilisation phase before the mission clock starts [s, sim time]
ALT = 100.0        # patrol altitude [m]
VMAX = 38.0        # horizontal speed limit [m/s]

METHOD = os.environ.get("HFAI_METHOD", "HFAI")
SEED = int(os.environ.get("HFAI_SEED", "0"))
N_EPOCHS = int(os.environ.get("HFAI_EPOCHS", "30"))
N_UAV = int(os.environ.get("HFAI_NUAV", "3"))
OUTDIR = os.environ.get("HFAI_OUT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs"))


def params():
    return core.Params(mu_leave=tuple(MU_AIS), n_epochs=N_EPOCHS, n_uav=N_UAV)


def cfg():
    c = dict(runner.BASE)
    c.update(runner.METHODS[METHOD])
    return c


def truth(P):
    return AISTruth(P, SEED)


def cell_of(P, x, y):
    return (int(np.clip(y // P.fine_m, 0, P.G - 1)), int(np.clip(x // P.fine_m, 0, P.G - 1)))


def centre(P, rc):
    return ((rc[1] + 0.5) * P.fine_m, (rc[0] + 0.5) * P.fine_m)


# ---------------------------------------------------------------- codecs
H_OBS = struct.Struct("<BHBHHd")      # type, step, uav, r, c, wall-clock send time
H_PLAN = struct.Struct("<BHBHHd")
H_UP = struct.Struct("<BHHd")         # type, epoch, n_cells, send time
H_DOWN = struct.Struct("<BHd")        # type, epoch, send time
CELL_UP = struct.Struct("<B3f")       # cell index, three log-likelihood ratios


def enc_obs(k, u, rc, labels):
    return H_OBS.pack(1, k, u, rc[0], rc[1], time.time()) + bytes(labels)


def dec_obs(b):
    _, k, u, r, c, ts = H_OBS.unpack_from(b)
    return k, u, (r, c), list(b[H_OBS.size:]), ts


def enc_plan(k, u, rc):
    return H_PLAN.pack(2, k, u, rc[0], rc[1], time.time())


def dec_plan(b):
    _, k, u, r, c, ts = H_PLAN.unpack_from(b)
    return k, u, (r, c), ts


def enc_up(e, cells):
    out = [H_UP.pack(3, e, len(cells), time.time())]
    for ci, ll in cells:
        out.append(CELL_UP.pack(ci, *[float(v) for v in ll]))
    return b"".join(out)


def dec_up(b):
    _, e, n, ts = H_UP.unpack_from(b)
    cells, o = [], H_UP.size
    for _ in range(n):
        v = CELL_UP.unpack_from(b, o); o += CELL_UP.size
        cells.append((v[0], np.array(v[1:])))
    return e, cells, ts


def enc_down(e, q, tasks, ack):
    """Belief after the ship's own sensing (NC x 3 float32, empty state implied), task cells
    and a bitmap of the cells whose uplink of epoch e-1 was received."""
    bits = np.packbits(np.asarray(ack, bool)).tobytes()
    return (H_DOWN.pack(4, e, time.time()) + q[:, 1:].astype("<f4").tobytes()
            + bytes([255 if t is None else int(t) for t in tasks]) + bits)


def dec_down(b, P, n_uav):
    _, e, ts = H_DOWN.unpack_from(b)
    o = H_DOWN.size
    q3 = np.frombuffer(b[o:o + P.NC * 12], "<f4").reshape(P.NC, 3).astype(float)
    o += P.NC * 12
    tasks = [None if x == 255 else x for x in b[o:o + n_uav]]
    o += n_uav
    ack = np.unpackbits(np.frombuffer(b[o:], np.uint8))[:P.NC].astype(bool)
    q = np.concatenate([np.maximum(1 - q3.sum(1, keepdims=True), 1e-9), q3], 1)
    return e, q / q.sum(1, keepdims=True), tasks, ack, ts


# ---------------------------------------------------------------- guidance law
A_MAX = 7.0        # acceleration demanded from the onboard velocity controller [m/s^2]
K_V = 2.7          # velocity gain of the onboard controller (SDF velocityGain)


def guidance(p, wp, t_rem, v_act, dt=None, vmax=34.0, alt=100.0):
    """Velocity set-point (world frame) towards the planned cell centre.

    The desired velocity (feed-forward arrival within the remaining step time,
    reduced when the altitude error grows) is passed to the onboard velocity
    controller as an increment on the measured velocity, bounded so that the
    demanded acceleration never exceeds A_MAX; this bounds the attitude and
    prevents controller wind-up during turns and reversals."""
    d = np.asarray(wp, float) - p[:2]
    dist = np.linalg.norm(d)
    v = d / max(t_rem, 1.5) + (0.8 * d / dist * min(dist, 3.0) / 3.0 if dist > 1e-6 else 0.0)
    sp = np.linalg.norm(v)
    if sp > vmax:
        v *= vmax / sp
    ez = alt - p[2]
    v *= max(0.25, 1.0 - abs(ez) / 25.0)
    dv = v - np.asarray(v_act, float)[:2]
    lim = A_MAX / K_V
    n = np.linalg.norm(dv)
    if n > lim:
        v = np.asarray(v_act, float)[:2] + dv * lim / n
    vz = float(np.clip(1.2 * ez, -4, 4))
    return v, vz
