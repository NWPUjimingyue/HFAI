"""UAV node: flight control of one Gazebo quadrotor, fine-level filtering on a
replica of the UAV-layer filter bank, mesh exchange and sequential planning.

usage: uav_node.py <uav index>
"""
import sys, time, pickle, math
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from rclpy.serialization import serialize_message
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool, UInt8MultiArray

import sitl_common as C
from hfai import core, sim, runner

QOS = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_ALL, depth=200)
QOS_TL = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=50,
                    durability=DurabilityPolicy.TRANSIENT_LOCAL)


class UAVNode(Node):
    def __init__(self, u):
        super().__init__(f"uav{u}_hfai")
        self.u = u
        self.P = C.params()
        self.cfg = C.cfg()
        self.truth = C.truth(self.P)
        self.n = C.N_UAV
        self.rng = np.random.default_rng([C.SEED, 2, u])
        self.W = core.fine_transitions(self.P)
        self.bank = runner.Bank(self.P, self.W, self.P.mode_switch)
        self.psi = C.PSI_MODEL.copy()
        self.bank.start(self.psi)
        self.shipm = sim.Ship(self.P, C.PSI_ALPHA)          # replica of the ship's coarse prediction
        self.mu = np.array(self.P.mu_leave)
        self.qt_prev = None; self.lam_prev = None
        self.rho = core.relevance(self.P) if self.cfg["rho"] else np.ones(self.P.NC)
        self.lawn = None
        self.lawn_ptr = 0
        # ROS interfaces
        self.pub_cmd = self.create_publisher(Twist, f"/uav{u}/gazebo/command/twist", 10)
        self.pub_en = self.create_publisher(Bool, f"/uav{u}/enable", 10)
        self.pub_obs = self.create_publisher(UInt8MultiArray, "/hfai/mesh/obs", QOS)
        self.pub_plan = self.create_publisher(UInt8MultiArray, "/hfai/mesh/plan", QOS)
        self.pub_up = self.create_publisher(UInt8MultiArray, "/hfai/uplink", QOS)
        self.create_subscription(Odometry, f"/model/uav{u}/odometry", self.on_odom, 10)
        self.create_subscription(UInt8MultiArray, "/hfai/mesh/obs", self.on_obs, QOS)
        self.create_subscription(UInt8MultiArray, "/hfai/mesh/plan", self.on_plan, QOS)
        self.create_subscription(UInt8MultiArray, "/hfai/downlink", self.on_down, QOS_TL)
        self.create_subscription(Bool, "/hfai/done", lambda m: setattr(self, "done", True), QOS_TL)
        # state
        self.pose = None; self.vel = np.zeros(3); self.yaw = 0.0; self.R = np.eye(3)
        self.v_cmd = np.zeros(2); self._last_cmd_t = None; self.n_guard = 0
        self.obs = {}; self.plans = {}; self.down = {}
        self.k = 0                       # last completed step boundary
        self.phase = "takeoff"
        self.wp = None; self.wp_t = None
        self.qS = None; self.tasks = None
        self.cells = [None] * self.n     # actual cells of all UAVs at the last boundary
        self.log = dict(t=[], x=[], y=[], z=[], vx=[], vy=[], wpx=[], wpy=[], yaw=[], cmd=[])
        self.lat = dict(obs=[], plan=[], down=[])
        self.bytes = dict(obs=0, plan=0, up=0)
        self.n_msg = dict(obs=0, plan=0, up=0)
        self.cpu = 0.0
        self.energy = 0.0; self.path = 0.0; self._last_t = None; self._last_xy = None
        self.done = False

    # ------------------------------------------------------------ callbacks
    def on_odom(self, m):
        """Odometry (10 Hz, sim time) drives flight control and the HFAI logic."""
        p = m.pose.pose.position; q = m.pose.pose.orientation
        self.pose = np.array([p.x, p.y, p.z])
        self.yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        w, x, y, z = q.w, q.x, q.y, q.z
        self.R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                           [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                           [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        v = m.twist.twist.linear          # body frame (OdometryPublisher)
        self.vel = self.R @ np.array([v.x, v.y, v.z])
        self.tick(m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec)

    def on_obs(self, m):
        k, u, rc, labels, ts = C.dec_obs(bytes(m.data))
        self.obs.setdefault(k, {})[u] = (rc, labels)
        if u != self.u:
            self.lat["obs"].append(time.time() - ts)

    def on_plan(self, m):
        k, u, rc, ts = C.dec_plan(bytes(m.data))
        self.plans.setdefault(k, {})[u] = rc
        if u != self.u:
            self.lat["plan"].append(time.time() - ts)

    def on_down(self, m):
        e, q, tasks, ack, ts = C.dec_down(bytes(m.data), self.P, self.n)
        if e not in self.down:
            self.down[e] = (q, tasks, ack)
            self.lat["down"].append(time.time() - ts)

    def publish(self, pub, payload, key):
        msg = UInt8MultiArray(); msg.data = payload
        pub.publish(msg)
        self.bytes[key] += len(serialize_message(msg)); self.n_msg[key] += 1

    # ------------------------------------------------------------ flight control
    def fly(self, t_mis):
        if self.pose is None:
            return
        en = Bool(); en.data = True; self.pub_en.publish(en)
        x, y, z = self.pose
        if self.wp is None:
            self.wp = np.array([x, y]); self.wp_t = t_mis
        v, vz = C.guidance(self.pose, self.wp, self.wp_t - t_mis, self.vel[:2])
        vb = self.R.T @ np.array([v[0], v[1], vz])     # the velocity controller expects body-frame commands
        cmd = Twist()
        cmd.linear.x, cmd.linear.y, cmd.linear.z = float(vb[0]), float(vb[1]), float(vb[2])
        cmd.angular.z = float(np.clip(-1.0 * self.yaw, -0.5, 0.5))
        self.pub_cmd.publish(cmd)
        # logging, path and propulsion energy (rotary-wing model on the flown speed)
        tnow = t_mis
        vh = float(np.hypot(*self.vel[:2]))
        if self._last_t is not None and tnow > self._last_t and tnow >= 0:
            dt = tnow - self._last_t
            self.energy += float(core.rotor_power(vh)) * dt
            self.path += float(np.hypot(x - self._last_xy[0], y - self._last_xy[1]))
        self._last_t, self._last_xy = tnow, (x, y)
        L = self.log
        L["t"].append(t_mis); L["x"].append(x); L["y"].append(y); L["z"].append(z)
        L["vx"].append(self.vel[0]); L["vy"].append(self.vel[1]); L["wpx"].append(self.wp[0]); L["wpy"].append(self.wp[1])
        L["yaw"].append(math.acos(max(-1.0, min(1.0, self.R[2, 2])))); L["cmd"].append(float(np.hypot(v[0], v[1])))

    # ------------------------------------------------------------ HFAI logic
    def sense(self, k):
        rc = C.cell_of(self.P, self.pose[0], self.pose[1])
        fp = core.footprint(self.P, *rc)
        labels, _ = core.uav_observe(self.P, fp, self.truth.occupancy(k), self.rng)
        self.publish(self.pub_obs, C.enc_obs(k, self.u, rc, labels), "obs")

    def plan(self, k_next):
        """Plan the move for step k_next after the plans of lower-index UAVs."""
        P, cfg = self.P, self.cfg
        me = self.cells[self.u]
        if cfg["obj"] == "lawn":
            if self.lawn is None:
                self.lawn = sim.lawnmower_path(P, self.n, self.u, me)
            wp = self.lawn[self.lawn_ptr % len(self.lawn)]
            if tuple(me) == tuple(wp):
                self.lawn_ptr += 1; wp = self.lawn[self.lawn_ptr % len(self.lawn)]
            return (me[0] + int(np.sign(wp[0] - me[0])), me[1] + int(np.sign(wp[1] - me[1])))
        wk = {}
        for uu in range(self.u):
            sim._commit(P, self.bank, wk, self.plans[k_next][uu])
        best, bm = -np.inf, (0, 0)
        for m in sim.MOVES:
            rc = (me[0] + m[0], me[1] + m[1])
            if not (0 <= rc[0] < P.G and 0 <= rc[1] < P.G):
                continue
            v = sim._fp_value(P, self.bank, wk, self.qS, self.psi, self.rho, rc, cfg)
            v -= cfg["kg"] * sim.d_task(P, rc, self.tasks[self.u]) + 0.004 * sim.STEP_E[sim.move_kind(m)]
            v += 1e-9 * self.rng.random()
            if v > best:
                best, bm = v, m
        return (me[0] + bm[0], me[1] + bm[1])

    def tick(self, now):
        if self.done:
            raise SystemExit
        t_mis = now - C.T0
        c0 = time.process_time()
        self.fly(t_mis)
        P = self.P
        M = P.M
        if self.phase == "takeoff":
            if t_mis >= 0 and self.pose is not None:
                self.cells[self.u] = C.cell_of(P, self.pose[0], self.pose[1])
                self.phase = "wait_down"; self.epoch = 0
        if self.phase == "wait_down":
            if self.epoch in self.down:
                q, tasks, ack = self.down[self.epoch]
                om = np.zeros((self.P.NC, 3))
                if self.epoch > 0 and self.qt_prev is not None:
                    # reconstruct the ship's posterior of the previous epoch from its broadcast and
                    # the acknowledged likelihoods, then evaluate the persistence weight (Eq. 10)
                    lq = np.log(np.maximum(self.qt_prev, 1e-300))
                    lq[ack, 1:] += self.lam_prev[ack]
                    qp = np.exp(lq - lq.max(1, keepdims=True)); qp /= qp.sum(1, keepdims=True)
                    self.shipm.q = qp.copy(); self.shipm.predict()
                    om = np.clip((1 - self.mu)[None] * qp[:, 1:] / np.maximum(self.shipm.q[:, 1:], 1e-300), 0, 1)
                    self.bank.store(ack)
                self.bank.new_epoch(om)
                self.qS, self.tasks, self.qt_prev = q, tasks, q
                self.phase = "predict"
        if self.phase == "predict":
            self.bank.predict()
            self.k_next = self.k + 1
            self.phase = "plan"
        if self.phase == "plan":
            have = self.plans.get(self.k_next, {})
            if all(uu in have for uu in range(self.u)) and (self.k_next in self.obs or self.k == 0 or True):
                # other UAVs' current cells are known from the last observation round
                rc = self.plan(self.k_next)
                self.publish(self.pub_plan, C.enc_plan(self.k_next, self.u, rc), "plan")
                self.plans.setdefault(self.k_next, {})[self.u] = rc
                self.wp = np.array(C.centre(P, rc)); self.wp_t = self.k_next * P.dt
                self.phase = "fly"
        if self.phase == "fly":
            if t_mis >= self.k_next * P.dt:
                self.sense(self.k_next)
                self.phase = "wait_obs"
        if self.phase == "wait_obs":
            got = self.obs.get(self.k_next, {})
            if len(got) == self.n:
                for uu in range(self.n):
                    rc, labels = got[uu]
                    self.bank.update(core.footprint(P, *rc), labels, 0)
                    self.cells[uu] = rc
                self.k = self.k_next
                if self.k % M == 0:
                    self.lam_prev = self.bank.logc.copy()
                    if self.u == 0:            # relay UAV uplinks the layer's coarse likelihoods
                        cells = [(int(ci), self.bank.logc[ci]) for ci in np.nonzero(self.bank.touched)[0]]
                        self.publish(self.pub_up, C.enc_up(self.k // M - 1, cells), "up")
                    self.epoch = self.k // M
                    self.phase = "wait_down" if self.epoch < P.n_epochs else "finished"
                else:
                    self.phase = "predict"
        self.cpu += time.process_time() - c0

    def save(self):
        out = dict(u=self.u, log={k: np.array(v) for k, v in self.log.items()}, lat=self.lat, bytes=self.bytes,
                   n_msg=self.n_msg, cpu=self.cpu, energy=self.energy, path=self.path, n_guard=self.n_guard)
        pickle.dump(out, open(f"{C.OUTDIR}/uav{self.u}.pkl", "wb"))


def main():
    rclpy.init()
    node = UAVNode(int(sys.argv[1]))
    try:
        rclpy.spin(node)
    except (SystemExit, KeyboardInterrupt):
        pass
    node.save()
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
