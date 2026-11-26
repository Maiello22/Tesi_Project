"""Banco di prova cinematico senza ROS/Gazebo per inspection_node_v9: braccio che insegue i target del
CLIK (soluzione IK piu' vicina, velocita' limitata), marker del mondo taratura rilevati in modo ideale
(rumore opzionale). NON e' una simulazione fisica: serve a provare la logica di sicurezza."""
import math, sys, os, types, importlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ur5e_select as U
import yaml

def load_logic(path="inspection_node_v9"):
    return importlib.import_module(path)

GT = [(201, 0.0, 0.80, 1.5708), (202, 0.7794, 0.45, 1.0472), (203, -0.6062, 0.35, 2.0944), (204, 0.0, -0.90, -1.3090)]

def marker_T(x, y, yaw):
    n = np.array([-math.cos(yaw), -math.sin(yaw), 0.0])
    c = np.array([x, y, 0.0]) + np.array([math.cos(yaw) * -0.016, math.sin(yaw) * -0.016, 0.75])
    xa = np.array([0, 0, -1.0]); ya = np.cross(n, xa)
    T = np.eye(4); T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = xa, ya, n, c
    return T

class SimIO:
    def __init__(self, q0, dt=0.05, vmax=1.0, noise=True, seed=0, extra_dev=None):
        self.q = np.array(q0, float); self.goal = self.q.copy(); self.t = 0.0; self.dt = dt; self.vmax = vmax
        self.rng = np.random.default_rng(seed); self.noise = noise
        self.logs = []; self.states = []; self.logic = None
        self.markers = {i: marker_T(x, y, yaw) for i, x, y, yaw in GT}
        self.extra_dev = extra_dev          # f(t, q) -> dq aggiunto ai giunti reali (guasto di inseguimento)
        self.stale_after = None             # t dopo il quale /joint_states non arriva piu'
        self.q_t = 0.0; self.min_c_true = 1e9; self.cm_true = None
        self.sent = []
    def now(self): return self.t
    def ready(self): return True
    def joint_pos(self): return self.q.copy()
    def joint_age(self): return self.t - self.q_t
    def cam_pose(self): return U.fk_cam(self.q)
    def send_target(self, T):
        self.sent.append(T.copy())
        sols = U.ik_cam(T)
        best = None
        for s in sols:
            s = U.unwrap_to(s, self.q)
            d = float(np.sum((s - self.q) ** 2))
            if best is None or d < best[0]: best = (d, s)
        if best is not None: self.goal = best[1]
    def hold(self): self.goal = self.q.copy()
    def save_photo(self, name): return name + ".png"
    def write_csv(self, *a, **k): return ""
    def write_report(self, rows): self.report = rows
    def log(self, m): self.logs.append((round(self.t, 2), m))
    def state(self, m): self.states.append((round(self.t, 2), m))
    def step(self):
        self.t += self.dt
        d = self.goal - self.q; n = np.max(np.abs(d))
        if n > 1e-9:
            self.q = self.q + d * min(1.0, self.vmax * self.dt / n)
        if self.extra_dev: self.q = self.q + self.extra_dev(self.t, self.q)
        if self.stale_after is None or self.t < self.stale_after: self.q_t = self.t
        if self.cm_true is not None:
            self.min_c_true = min(self.min_c_true, self.cm_true.min_clearance(self.q))
        cam = self.cam_pose(); inv = np.linalg.inv(cam)
        for i, Tm in self.markers.items():
            Tc = inv @ Tm; v = Tc[:3, 3]
            if v[2] < 0.15 or np.linalg.norm(v) > 1.6: continue
            if abs(v[0] / v[2]) > 0.9 or abs(v[1] / v[2]) > 0.5: continue
            if np.dot(Tc[:3, 2], v / np.linalg.norm(v)) > -0.25: continue     # il marker guarda altrove
            Tn = Tc.copy()
            if self.noise:
                a = self.rng.normal(0, math.radians(0.4), 3)
                K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
                Tn[:3, :3] = (np.eye(3) + K) @ Tn[:3, :3]
                Tn[:3, 3] = v + self.rng.normal(0, 0.0008, 3)
            if self.logic is not None:
                self.logic.on_detection(self.t, i, cam @ Tn, Tn, stereo=True)

def params(mod, **over):
    p = dict(mod.DEFAULTS)
    y = yaml.safe_load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "inspection.yaml")))
    p.update(y["inspection_node"]["ros__parameters"]); p.update(over)
    return p

Q_START = [0.0, -1.5708, 0.0, -1.5708, 0.0, 0.0]

def run(mod, over=None, tmax=900.0, io_kw=None, hook=None):
    p = params(mod, **(over or {}))
    io = SimIO(Q_START, **(io_kw or {}))
    logic = mod.InspectionLogic(p, io); io.logic = logic
    if hook: hook(io, logic)
    while io.t < tmax and logic.state not in ("DONE", "SAFE_STOP"):
        io.step(); logic.tick()
    return io, logic