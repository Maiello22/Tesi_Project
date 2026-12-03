"""Modello di collisione dell'UR5e con ZED 2i (supporto + camera), per ur5e_select.py.

Solo numpy (+ scipy una tantum per generare i punti della camera). Frame: base_link, giunti q come in
/joint_states (stesso ordine e segno del DH standard UR, vedi ur5e_select.py).

Geometria
  link       capsula (asse p0-p1, raggio): spalla, braccio, gomito, avambraccio, polso 1/2/3. Gli assi
             sono quelli del DH; braccio e avambraccio sono traslati lungo l'asse dei giunti di
             shoulder_offset (0.138) ed elbow_offset (0.007), come nelle mesh di ur_macro.xacro.
             Raggi da physical_parameters.yaml (valori misurati a mano) piu' il margine.
  supporto   scatola 58 x 64 x 20 mm su tool0 (ur5e_zed2.urdf.xacro).
  camera     mesh zed2i.stl (inviluppo convesso, punti), nel frame camera_center del macro ZED:
             tool0 -> (0,-0.032,0.027) rpy(pi/2,-pi/2,0) -> (0,0,height/2) -> mesh a (-0.01,0,0).
  ambiente   suolo a z = ground_z (default 0: piano della base), cartelli degli altri marker (palo, cartello, basetta come in model.sdf).

Una configurazione e' in collisione se la distanza minima di una coppia (non adiacente) e' < margine.
"""
import math
from dataclasses import dataclass
from math import pi
import numpy as np
import ur5e_select as U

# ---- geometria -------------------------------------------------------------------------------
SHOULDER_OFFSET = 0.138
ELBOW_OFFSET = 0.007
R_SHOULDER, R_UPPER, R_ELBOW, R_FORE, R_WRIST, R_FLANGE = 0.060, 0.054, 0.060, 0.040, 0.045, 0.0375

SUPPORT = (0.058, 0.064, 0.020)                       # x, y, z; lo spigolo basso appoggia su tool0 (z da 0 a 0.02)
T_TOOL_CC = (U._T(U._rpy(pi / 2, -pi / 2, 0), (0, -0.032, 0.027)) @ U._T(np.eye(3), (0, 0, 0.015)))

def _camera_points(stl_npy):
    """Punti dell'inviluppo convesso della ZED nel frame tool0 (N,3)."""
    from scipy.spatial import ConvexHull
    v = np.unique(np.round(np.load(stl_npy), 5), axis=0) + np.array([-0.01, 0.0, 0.0])
    h = ConvexHull(v)
    pts = v[h.vertices]
    # infittisce le facce lunghe (spigoli) a passo ~1 cm cosi' la distanza dai capsuloidi non viene sottostimata
    extra = []
    for s in h.simplices:
        a, b, c = v[s]
        for i in range(1, 4):
            for j in range(1, 4 - i):
                extra.append(a + (b - a) * i / 4 + (c - a) * j / 4)
    pts = np.vstack([pts] + ([np.array(extra)] if extra else []))
    return (T_TOOL_CC[:3, :3] @ pts.T).T + T_TOOL_CC[:3, 3]

def _box_points(size, z0=0.0, step=0.01):
    xs = np.linspace(-size[0] / 2, size[0] / 2, max(2, int(size[0] / step) + 1))
    ys = np.linspace(-size[1] / 2, size[1] / 2, max(2, int(size[1] / step) + 1))
    zs = np.linspace(z0, z0 + size[2], max(2, int(size[2] / step) + 1))
    g = np.array(np.meshgrid(xs, ys, zs)).reshape(3, -1).T
    return g

# ---- ostacoli esterni ------------------------------------------------------------------------
@dataclass
class Sign:
    """Cartello di un marker (model.sdf): x, y, yaw del modello nel mondo (== base_link)."""
    x: float
    y: float
    yaw: float
    pole_r: float = 0.02
    pole_h: float = 0.75
    board: tuple = (0.03, 0.20, 0.20)     # spessore, larghezza, altezza
    board_z: float = 0.75
    base: tuple = (0.16, 0.16, 0.01)
    pole_dx: float = 0.03                  # palo e basetta sono a +0.03 m dal piano del cartello (retro)

    def _to_local(self, p):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        d = p - np.array([self.x, self.y, 0.0])
        return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], d[:, 2]], axis=1)

    def distance(self, P):
        """Distanza (N,) dai punti P (N,3) al cartello + palo + basetta (superficie, 0 se dentro)."""
        L = self._to_local(np.atleast_2d(P))
        def obb(center, size):
            q = np.abs(L - np.asarray(center)) - np.asarray(size) / 2
            out = np.linalg.norm(np.maximum(q, 0), axis=1)
            return out + np.minimum(np.max(q, axis=1), 0)
        d_board = obb((0, 0, self.board_z), self.board)
        d_base = obb((self.pole_dx, 0, self.base[2] / 2), self.base)
        # palo: cilindro verticale, asse a x = pole_dx
        r = np.linalg.norm(L[:, :2] - np.array([self.pole_dx, 0]), axis=1) - self.pole_r
        dz = np.maximum(-L[:, 2], L[:, 2] - self.pole_h)
        d_pole = np.where((r > 0) | (dz > 0), np.linalg.norm(np.stack([np.maximum(r, 0), np.maximum(dz, 0)], 1), axis=1),
                          np.maximum(r, dz))
        return np.minimum(np.minimum(d_board, d_base), d_pole)


@dataclass
class Box:
    """Ostacolo statico inserito a mano: scatola con centro (x,y,z) in base_link, dimensioni (sx,sy,sz)
    e rotazione yaw attorno a Z. Per tavoli, pareti, recinzioni, casse, altri robot (approssimati)."""
    x: float
    y: float
    z: float
    sx: float
    sy: float
    sz: float
    yaw: float = 0.0

    def distance(self, P):
        """Distanza (N,) dai punti P (N,3) alla superficie (0 se dentro)."""
        P = np.atleast_2d(P)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        d = P - np.array([self.x, self.y, self.z])
        L = np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], d[:, 2]], axis=1)
        q = np.abs(L) - np.array([self.sx, self.sy, self.sz]) / 2
        return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(np.max(q, axis=1), 0)

class CloudObstacle:
    """Nuvola di punti (N,3) in base_link come ostacolo (mappa di obstacle_map_node.py).
    Stessa interfaccia di Box e Sign: distance(P) -> (N,). I punti sono centri di voxel di lato `voxel`:
    si toglie mezzo voxel dalla distanza dal punto piu' vicino (cKDTree), quindi vicino alla superficie
    l'errore e' dell'ordine di +-voxel/2."""
    def __init__(self, pts, voxel=0.03):
        from scipy.spatial import cKDTree
        self.pts = np.asarray(pts, float).reshape(-1, 3)
        self.voxel = float(voxel)
        self.tree = cKDTree(self.pts) if len(self.pts) else None

    def distance(self, P):
        P = np.atleast_2d(P)
        if self.tree is None:
            return np.full(len(P), np.inf)
        d, _ = self.tree.query(P)
        return np.maximum(d - 0.5 * self.voxel, 0.0)

def boxes_from_list(v):
    """Lista piatta [x,y,z,sx,sy,sz,yaw_deg, ...] (7 valori per scatola; [-1] o vuota = nessuna)."""
    v = [float(x) for x in (v or [])]
    if len(v) < 7 or v[0] == -1.0 and len(v) == 1: return []
    if len(v) % 7: raise ValueError("obstacle_boxes: servono 7 valori per scatola (x y z sx sy sz yaw_deg)")
    return [Box(*v[i:i + 6], math.radians(v[i + 6])) for i in range(0, len(v), 7)]

# ---- cinematica dei link ----------------------------------------------------------------------
def _frames(q):
    M = U.T_BASE.copy(); Ms = []
    for i in range(6):
        M = M @ U._Ai(i, q[i]); Ms.append(M.copy())
    return Ms        # Ms[k] = frame k+1 (origine e assi) in base_link

def link_capsules(q):
    """Lista (nome, p0, p1, raggio) in base_link."""
    Ms = _frames(q)
    O = [m[:3, 3] for m in Ms]; Z = [m[:3, 2] for m in Ms]
    base = np.array([0.0, 0.0, 0.0])
    caps = [
        ("shoulder", base, O[0] + 0.0 * Z[0], R_SHOULDER),
        ("shoulder_lift", O[0], O[0] + SHOULDER_OFFSET * Z[0], R_SHOULDER),
        ("upper_arm", O[0] + SHOULDER_OFFSET * Z[0], O[1] + SHOULDER_OFFSET * Z[1], R_UPPER),
        ("elbow", O[1] + SHOULDER_OFFSET * Z[1], O[1] + ELBOW_OFFSET * Z[1], R_ELBOW),
        ("forearm", O[1] + ELBOW_OFFSET * Z[1], O[2] + ELBOW_OFFSET * Z[2], R_FORE),
        ("wrist_1", O[2], O[3], R_WRIST),
        ("wrist_2", O[3], O[4], R_WRIST),
        ("wrist_3", O[4], O[5], R_FLANGE),
    ]
    return caps, Ms

# coppie da controllare (nome_a, nome_b); i link adiacenti sono esclusi di proposito
TOOL = ("camera", "support")
LINKS_FAR_FROM_TOOL = ("wrist_1", "forearm", "elbow", "upper_arm", "shoulder_lift", "shoulder")
SELF_PAIRS = [("wrist_2", "elbow"), ("wrist_2", "upper_arm"), ("wrist_2", "shoulder_lift"),
              ("wrist_2", "shoulder"), ("wrist_1", "upper_arm"), ("wrist_1", "shoulder_lift"), ("wrist_1", "shoulder"),
              ("wrist_3", "forearm"), ("wrist_3", "elbow"), ("wrist_3", "upper_arm"),
              ("wrist_3", "shoulder_lift"), ("wrist_3", "shoulder")]

def _seg_pts(p0, p1, n):
    """Punti equispaziati sul segmento, (n,3)."""
    t = np.linspace(0, 1, n)[:, None]
    return p0 + (p1 - p0) * t

def _pts_seg_dist(P, a, b):
    ab = b - a; L2 = float(ab @ ab)
    if L2 < 1e-12: return np.linalg.norm(P - a, axis=1)
    t = np.clip(((P - a) @ ab) / L2, 0, 1)
    return np.linalg.norm(P - (a + t[:, None] * ab), axis=1)

def _seg_seg_dist(a0, a1, b0, b1):
    """Distanza minima tra due segmenti."""
    u, v, w = a1 - a0, b1 - b0, a0 - b0
    a, b, c, d, e = u @ u, u @ v, v @ v, u @ w, v @ w
    D = a * c - b * b
    sN, sD, tN, tD = (D, D, D, D)
    if D < 1e-12: sN, sD, tN, tD = 0.0, 1.0, e, c
    else:
        sN, tN = (b * e - c * d), (a * e - b * d)
        if sN < 0: sN, tN, tD = 0.0, e, c
        elif sN > sD: sN, tN, tD = sD, e + b, c
    if tN < 0:
        tN = 0.0
        sN, sD = (0.0, sD) if -d < 0 else ((sD, sD) if -d > a else (-d, a))
    elif tN > tD:
        tN = tD
        sN, sD = (0.0, sD) if (-d + b) < 0 else ((sD, sD) if (-d + b) > a else ((-d + b), a))
    sc = 0.0 if abs(sN) < 1e-12 else sN / sD
    tc = 0.0 if abs(tN) < 1e-12 else tN / tD
    return float(np.linalg.norm(w + sc * u - tc * v))

class CollisionModel:
    def __init__(self, stl_npy=None, margin=0.02, signs=None, boxes=None, ground_z=0.0):
        self.margin = margin
        self.ground_z = float(ground_z)          # quota del suolo in base_link [m]; 0 = piano della base (comportamento storico)
        self.signs = list(signs or [])
        self.boxes = list(boxes or [])          # ostacoli statici inseriti a mano (restano anche se i cartelli cambiano)
        self.cloud = None                       # CloudObstacle dalla nuvola di punti (None = nessuna)
        import os
        here = os.path.dirname(os.path.abspath(__file__))
        pre = os.path.join(here, "ur5e_zed_points.npy")         # punti della camera gia' pronti (tool0), senza scipy
        if stl_npy is None and os.path.exists(pre):
            self.cam_pts = np.load(pre).astype(float)
        else:
            self.cam_pts = _camera_points(stl_npy or os.path.join(here, "coll", "zed_verts.npy"))   # tool0
        self.sup_pts = _box_points(SUPPORT, z0=0.0)             # tool0, centrato su x,y
        self.tool_pts = np.vstack([self.cam_pts, self.sup_pts])

    def set_signs(self, signs): self.signs = list(signs)
    def set_boxes(self, boxes): self.boxes = list(boxes)
    def set_cloud(self, cloud): self.cloud = cloud

    def min_clearance(self, q, detail=False):
        """Minimo spazio libero [m] (negativo = compenetrazione) e coppia critica."""
        caps, Ms = link_capsules(q)
        C = {n: (p0, p1, r) for n, p0, p1, r in caps}
        T6 = Ms[5]
        tool_w = (T6[:3, :3] @ self.tool_pts.T).T + T6[:3, 3]
        best, who = np.inf, None
        def upd(d, name):
            nonlocal best, who
            if d < best: best, who = d, name
        # utensile vs link lontani (wrist_3 e' adiacente al supporto: escluso)
        for n in LINKS_FAR_FROM_TOOL:
            p0, p1, r = C[n]
            upd(float(_pts_seg_dist(tool_w, p0, p1).min() - r), f"utensile-{n}")
        # link tra loro
        for a, b in SELF_PAIRS:
            pa0, pa1, ra = C[a]; pb0, pb1, rb = C[b]
            upd(_seg_seg_dist(pa0, pa1, pb0, pb1) - ra - rb, f"{a}-{b}")
        # suolo
        for n, (p0, p1, r) in C.items():
            if n in ("shoulder", "shoulder_lift"): continue
            upd(min(p0[2], p1[2]) - r - self.ground_z, f"suolo-{n}")
        upd(float(tool_w[:, 2].min()) - self.ground_z, "suolo-utensile")
        # cartelli dei marker, ostacoli statici e nuvola di punti
        obst = [(f"cartello{i}", o) for i, o in enumerate(self.signs)] + \
               [(f"ostacolo{i}", o) for i, o in enumerate(self.boxes)]
        if self.cloud is not None:
            obst.append(("nuvola", self.cloud))
        if obst:
            body = []
            for n, (p0, p1, r) in C.items():
                if n in ("shoulder", "shoulder_lift"): continue
                k = max(2, int(np.linalg.norm(p1 - p0) / 0.02) + 1)
                body.append((n, _seg_pts(p0, p1, k), r))
            for name, o in obst:
                d = o.distance(tool_w); upd(float(d.min()), f"{name}-utensile")
                for n, P, r in body:
                    upd(float(o.distance(P).min() - r), f"{name}-{n}")
        return (best, who) if detail else best

    def collides(self, q, margin=None):
        return self.min_clearance(q) < (self.margin if margin is None else margin)

    def path_collides(self, q_from, q_to, steps=12, margin=None):
        """Controlla il percorso lineare in giunti. Restituisce (collide, s_critico).
        Se la partenza e' gia' sotto il margine (braccio fermo vicino a un ostacolo dopo un blocco) il
        percorso e' accettato purché non peggiori lo spazio libero iniziale (tolleranza 2 mm): altrimenti
        ogni uscita sarebbe 'ostacolo' e il braccio resterebbe bloccato."""
        q_from, q_to = np.asarray(q_from, float), np.asarray(q_to, float)
        m = self.margin if margin is None else margin
        thr = min(m, self.min_clearance(q_from) - 0.002)
        for s in np.linspace(0, 1, steps + 1)[1:]:
            if self.min_clearance((1 - s) * q_from + s * q_to) < thr: return True, float(s)
        return False, None