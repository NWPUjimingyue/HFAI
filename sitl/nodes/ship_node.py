"""Ship node: coarse generative model, own radar/AIS/EO sensing, epistemic
tasking, belief downlink, likelihood-uplink fusion and evaluation."""
import time, pickle
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from rclpy.serialization import serialize_message
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool, UInt8MultiArray
from scipy.special import logsumexp

import sitl_common as C
from hfai import core, sim, runner

QOS = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_ALL, depth=200)
QOS_TL = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=50,
                    durability=DurabilityPolicy.TRANSIENT_LOCAL)


class ShipNode(Node):
    def __init__(self):
        super().__init__("ship_hfai")
        self.P = P = C.params()
        self.cfg = C.cfg()
        self.truth = C.truth(P)
        self.ship = sim.Ship(P, C.PSI_ALPHA)
        self.ship.R, self.ship.E = runner.ship_sensors(P)
        self.ack = np.zeros(P.NC, bool)
        self.rng_ship = np.random.default_rng([C.SEED, 1])
        self.rho = core.relevance(P) if self.cfg["rho"] else np.ones(P.NC)
        self.n = C.N_UAV
        self.pub_down = self.create_publisher(UInt8MultiArray, "/hfai/downlink", QOS_TL)
        self.pub_done = self.create_publisher(Bool, "/hfai/done", QOS_TL)
        self.create_subscription(UInt8MultiArray, "/hfai/uplink", self.on_up, QOS)
        self.pos = [None] * self.n
        for u in range(self.n):
            self.create_subscription(Odometry, f"/model/uav{u}/odometry", lambda m, u=u: self.on_odom(u, m), 5)
        self.up = {}
        self.e = 0
        self.state = "start"
        self.tasks = [None] * self.n
        self.hist = {k: [] for k in ("kl", "kl_threat", "acc", "kl_w", "t_wall", "lat_up", "wait_up")}
        self.ident, self.last_alive = {}, {}
        self.bytes = dict(down=0, up_rx=0); self.n_msg = dict(down=0, up_rx=0)
        self.cpu = 0.0
        self.t_start_wall = None
        self.finished = False

    def on_odom(self, u, m):
        p = m.pose.pose.position
        self.pos[u] = C.cell_of(self.P, p.x, p.y)
        if u == 0 and not self.finished:          # UAV-0 odometry stamps provide the simulation clock
            self.tick(m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec)

    def on_up(self, m):
        e, cells, ts = C.dec_up(bytes(m.data))
        self.up[e] = cells
        self.hist["lat_up"].append(time.time() - ts)
        self.bytes["up_rx"] += len(serialize_message(m)); self.n_msg["up_rx"] += 1

    def downlink(self):
        """Predict, own sensing, tasking and belief broadcast for epoch self.e."""
        P, cfg, ship = self.P, self.cfg, self.ship
        if self.e > 0:
            ship.predict()
        s_true = self.truth.coarse_state(self.e * P.M)
        o_r, o_a, o_e = core.ship_observe(P, s_true, ship.R, self.rng_ship, ship.E)
        ship.own_update(o_r, o_a, o_e)
        qS, psi = ship.q.copy(), ship.psi()
        pos = [p if p is not None else core.ship_fine_pos(P) for p in self.pos]
        prev = self.tasks if (self.e and None not in self.tasks) else None
        if cfg["task"] == "cond":
            self.tasks = sim.task_cond_greedy(P, qS, psi, self.rho, pos, prev)
        elif cfg["task"] in ("fine", "exist"):
            self.tasks = sim.task_distinct(P, qS, psi, pos, prev, cfg["task"])
        else:
            self.tasks = [None] * self.n
        msg = UInt8MultiArray(); msg.data = C.enc_down(self.e, qS, list(self.tasks), self.ack)
        self.pub_down.publish(msg)
        self.bytes["down"] += len(serialize_message(msg)); self.n_msg["down"] += 1
        self.qS_sent = qS

    def fuse_and_score(self, e):
        P, ship = self.P, self.ship
        self.ack = np.zeros(P.NC, bool)
        for ci, ll3 in self.up.get(e, []):
            self.ack[ci] = True
            ll = np.concatenate([[0.0], ll3])
            if self.cfg["fusion"] == "post":
                lq = np.log(np.maximum(self.qS_sent[ci], 1e-300)) + ll
                ll = lq - logsumexp(lq)
            ship.fuse(ci, ll)
        s_end = self.truth.coarse_epoch(e)
        q = ship.q
        nll = -np.log(np.maximum(q[np.arange(P.NC), s_end], 1e-12))
        self.hist["kl"].append(nll.mean())
        thr = s_end >= 2
        self.hist["kl_threat"].append(nll[thr].mean() if thr.any() else np.nan)
        self.hist["acc"].append((q.argmax(1) == s_end).mean())
        rho = core.relevance(P)
        self.hist["kl_w"].append((rho * nll).sum() / rho.sum())
        self.hist["t_wall"].append(time.time() - self.t_start_wall)
        for tid, ci, s in self.truth.epoch_targets(e):
            self.last_alive[tid] = e
            if tid not in self.ident and s_end[ci] == s and q[ci, s] >= 0.9:
                self.ident[tid] = e - self.truth.birth_epoch[tid] + 1

    def tick(self, now):
        t_mis = now - C.T0
        c0 = time.process_time()
        P = self.P
        if self.state == "start" and t_mis >= 0:
            self.t_start_wall = time.time()
            self.downlink(); self.state = "run"
        elif self.state == "run":
            t_end = (self.e + 1) * P.M * P.dt
            if t_mis >= t_end:
                if self.e in self.up or t_mis >= t_end + 5.0 or self.cfg["obj"] == "none":
                    self.hist["wait_up"].append(t_mis - t_end)
                    self.fuse_and_score(self.e)
                    self.e += 1
                    if self.e >= P.n_epochs:
                        self.finish(); return
                    self.downlink()
        self.cpu += time.process_time() - c0

    def finish(self):
        tti = []
        for tid, le in self.last_alive.items():
            s = self.truth.cls[tid]
            tti.append((s, self.ident[tid], 1) if tid in self.ident else (s, le - self.truth.birth_epoch[tid] + 1, 0))
        out = dict(method=C.METHOD, seed=C.SEED, hist={k: np.array(v) for k, v in self.hist.items()}, tti=np.array(tti),
                   bytes=self.bytes, n_msg=self.n_msg, cpu=self.cpu, wall=time.time() - self.t_start_wall)
        pickle.dump(out, open(f"{C.OUTDIR}/ship.pkl", "wb"))
        m = Bool(); m.data = True
        self.pub_done.publish(m)
        self.get_logger().info("mission finished: LL %.3f  LLthr %.3f" % (np.mean(self.hist["kl"][10:]), np.nanmean(self.hist["kl_threat"][10:])))
        self.finished = True
        self.create_timer(2.0, self._quit)

    def _quit(self):
        raise SystemExit


def main():
    rclpy.init()
    node = ShipNode()
    try:
        rclpy.spin(node)
    except (SystemExit, KeyboardInterrupt):
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
