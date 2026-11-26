"""Selezione della configurazione IK dell'UR5e per una posa della camera (ZED su tool0).

Solo numpy. Convenzioni: giunti q = [q1..q6] come in /joint_states (stesso ordine e segno del DH
standard UR); pose 4x4 nel frame base_link; la camera e' il frame zed_left_camera_frame_optical.

Uso tipico nell'ispezione:
    sel = select_config(T_cam_target, q_current)          # prima di inviare la posa di foto
    if sel.status != "ok": segnala sel.status e salta il marker
    wps = joint_waypoints_path(q_current, sel.path)       # pose intermedie lungo il percorso in giunti
                                                          # (sel.path ha un passaggio intermedio se il percorso diretto e' bloccato)
"""
import math
import time
from dataclasses import dataclass, field
import numpy as np
from math import pi, sin, cos

# ---- parametri (UR5e, DH standard) ------------------------------------------------------------
D = [0.1625, 0, 0, 0.1333, 0.0997, 0.0996]
A = [0, -0.425, -0.3922, 0, 0, 0]
AL = [pi / 2, 0, 0, pi / 2, -pi / 2, 0]

def _Rx(a): c, s = cos(a), sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
def _Ry(a): c, s = cos(a), sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def _Rz(a): c, s = cos(a), sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
def _rpy(r, p, y): return _Rz(y) @ _Ry(p) @ _Rx(r)
def _T(R=np.eye(3), p=(0, 0, 0)):
    M = np.eye(4); M[:3, :3] = R; M[:3, 3] = p; return M

T_BASE = _T(_Rz(pi))      # base_link -> base del DH (rotazione di 180 gradi attorno a z)
# tool0 -> frame ottico della camera sinistra (supporto + ZED, vedi recap)
T_CAM = (_T(_rpy(pi / 2, -pi / 2, 0), (0, -0.032, 0.027)) @ _T(np.eye(3), (0, 0, 0.015))
         @ _T(np.eye(3), (-0.01, 0.06, 0)) @ _T(_rpy(-pi / 2, 0, -pi / 2)))

@dataclass
class Params:
    w_min: float = 0.03            # soglia di manipolabilita' (la stessa del DLS del CLIK)
    joint_limit: float = 2 * pi    # UR5e: +-360 gradi
    limit_margin: float = math.radians(10)
    z_min: float = 0.0             # gomito, polso e camera sopra il piano della base [m] (None = nessun controllo)
    alpha: float = 1.0             # peso del termine di manovrabilita'
    beta: float = 0.05             # peso dello spostamento nei giunti [1/rad^2]
    w_ref: float = 0.08            # manipolabilita' di riferimento (circa il massimo utile)
    same_branch_first: bool = True # prima il ramo corrente; si cambia solo se non ce n'e' uno valido
    roll_candidates: tuple = (0.0,)  # rotazioni (rad) della camera attorno all'asse ottico da provare
    path_steps: int = 20           # campioni per il controllo del percorso in giunti
    check_path: bool = True        # False = solo la posa (utile in pianificazione, quando q_corrente non e' quella di partenza)
    collision: object = None       # ur5e_collision.CollisionModel (None = nessun controllo di collisione, solo z_min)
    path_collision_steps: int = 12 # campioni del controllo di collisione lungo il percorso in giunti
    via_configs: tuple = ()        # configurazioni (6,) di passaggio: se il percorso diretto e' bloccato (collisione o
                                   # singolarita') si prova q_corrente -> via -> q_scelta (due tratti nei giunti)
    via_max_candidates: int = 3    # candidati (i migliori per costo) per cui si provano i passaggi
    via_max_tries: int = 4         # passaggi provati per candidato (i piu' vicini nei giunti)
    via_deadline: float = None     # time.monotonic() oltre il quale non si cercano piu' passaggi (la ricerca blocca il nodo)
    use_rrt: bool = False          # se anche i passaggi falliscono: pianificatore RRT-Connect nello spazio dei giunti (fase B)
    rrt_deadline: float = None     # time.monotonic() oltre il quale il pianificatore si ferma
    rrt_max_candidates: int = 2    # candidati (i migliori per costo) per cui si prova il pianificatore
    rrt_step_deg: float = 12.0     # lunghezza massima di un ramo dell'albero [gradi, norma del vettore dei giunti]

def _Ai(i, t):
    ct, st, ca, sa = cos(t), sin(t), cos(AL[i]), sin(AL[i])
    return np.array([[ct, -st * ca, st * sa, A[i] * ct], [st, ct * ca, -ct * sa, A[i] * st],
                     [0, sa, ca, D[i]], [0, 0, 0, 1]])

def _wrap(x): return (x + pi) % (2 * pi) - pi

def fk_tool0(q):
    M = T_BASE.copy()
    for i in range(6): M = M @ _Ai(i, q[i])
    return M

def fk_cam(q): return fk_tool0(q) @ T_CAM

def joint_positions(q):
    """Origini dei sistemi dei giunti 2..6 e della camera in base_link (per i controlli di ostacolo)."""
    M = T_BASE.copy(); pts = []
    for i in range(6):
        M = M @ _Ai(i, q[i])
        if i >= 1: pts.append(M[:3, 3].copy())
    pts.append((M @ T_CAM)[:3, 3].copy())
    return pts

def ik_tool0(T06):
    """Fino a 8 soluzioni per la posa di tool0 nel frame DH-base. Giunti in (-pi, pi]."""
    sols = []; R = T06[:3, :3]; p06 = T06[:3, 3]; p05 = p06 - D[5] * R[:, 2]
    rho = math.hypot(p05[0], p05[1])
    if rho < abs(D[3]) - 1e-9: return sols
    for s1 in (1, -1):
        t1 = math.atan2(p05[1], p05[0]) + s1 * math.acos(max(-1, min(1, D[3] / rho))) + pi / 2
        c1, s1_ = cos(t1), sin(t1)
        arg = (p06[0] * s1_ - p06[1] * c1 - D[3]) / D[5]
        if abs(arg) > 1 + 1e-9: continue
        for s5 in (1, -1):
            t5 = s5 * math.acos(max(-1, min(1, arg))); sin5 = sin(t5)
            if abs(sin5) < 1e-9: t6 = 0.0
            else: t6 = math.atan2((-R[0, 1] * s1_ + R[1, 1] * c1) / sin5, (R[0, 0] * s1_ - R[1, 0] * c1) / sin5)
            T14 = np.linalg.inv(_Ai(0, t1)) @ T06 @ np.linalg.inv(_Ai(5, t6)) @ np.linalg.inv(_Ai(4, t5))
            t234 = math.atan2(T14[1, 0], T14[0, 0]); px, py = T14[0, 3], T14[1, 3]
            c3 = (px * px + py * py - A[1] ** 2 - A[2] ** 2) / (2 * A[1] * A[2])
            if abs(c3) > 1 + 1e-9: continue
            for s3 in (1, -1):
                t3 = s3 * math.acos(max(-1, min(1, c3)))
                t2 = math.atan2(py, px) - math.atan2(A[2] * sin(t3), A[1] + A[2] * cos(t3))
                sols.append(np.array([_wrap(x) for x in (t1, t2, t3, t234 - t2 - t3, t5, t6)]))
    return sols

def ik_cam(T_cam_base):
    """Soluzioni per una posa della camera in base_link."""
    return ik_tool0(np.linalg.inv(T_BASE) @ T_cam_base @ np.linalg.inv(T_CAM))

def det_factors(q):
    """I tre fattori il cui prodotto da' w: gomito sin q3, polso sin q5, spalla."""
    return (sin(q[2]), sin(q[4]),
            A[1] * cos(q[1]) + A[2] * cos(q[1] + q[2]) + D[4] * sin(q[1] + q[2] + q[3]))

def manipulability(q):
    """w = |det J|, indipendente dal punto utensile (formula chiusa, UR5e)."""
    f3, f5, fs = det_factors(q)
    return abs(A[1] * A[2] * f3 * f5 * fs)

def branch(q):
    """Ramo IK come terna di segni (gomito, polso, spalla)."""
    return tuple(int(np.sign(f)) for f in det_factors(q))

def unwrap_to(q, q_ref, limit=2 * pi):
    """Per ogni giunto sceglie, tra q, q+-2pi, l'equivalente piu' vicino a q_ref che rispetta il limite."""
    out = np.array(q, float)
    for i in range(6):
        cands = [out[i] + k * 2 * pi for k in (-1, 0, 1) if abs(out[i] + k * 2 * pi) <= limit]
        out[i] = min(cands, key=lambda c: abs(c - q_ref[i])) if cands else out[i]
    return out

@dataclass
class Selection:
    status: str                       # ok | fuori portata | quasi singolare | fuori limiti | ostacolo | percorso singolare
    q: np.ndarray = None
    w: float = 0.0
    branch: tuple = None
    cost: float = None
    roll: float = 0.0
    candidates: list = field(default_factory=list)   # (cost, w, branch, roll, q) di tutti i validi
    reasons: dict = field(default_factory=dict)      # soluzioni scartate per causa (tutti i roll)
    path: list = None                 # configurazioni da raggiungere in ordine (l'ultima e' q); con via: [q_via, q]
    via: bool = False                 # True = percorso diretto bloccato, si passa da una configurazione intermedia
    reasons0: dict = field(default_factory=dict)     # scarti del solo primo roll (0 = camera dritta): decidono lo stato
    detail: list = field(default_factory=list)       # primi scarti con ramo, distanza e link critico (per il log)
    note: str = ""                    # compilata dal chiamante (es. perche' con roll 0 non andava)

_CAUSES = ("fuori portata", "fuori limiti", "ostacolo", "quasi singolare", "percorso singolare")

def _bstr(b): return "(" + ",".join("+" if s > 0 else "-" for s in b) + ")"

def _rolled(T, roll):
    """Posa T ruotata di 'roll' attorno al proprio asse z (l'asse ottico)."""
    return T @ _T(_Rz(roll))

def path_min_w(q_from, q_to, steps=20):
    """Minimo di w sul percorso lineare nello spazio dei giunti (il CLIK/la traiettoria lo segue da vicino)."""
    return min(manipulability((1 - s) * q_from + s * q_to) for s in np.linspace(0, 1, steps + 1))

def _seg_free(qa, qb, prm):
    """Tratto qa -> qb libero: w non scende sotto min(w_min, w di partenza) e nessuna collisione."""
    if path_min_w(qa, qb, prm.path_steps) < min(prm.w_min, manipulability(qa)) - 1e-3: return False
    cm = prm.collision
    if cm is not None and cm.path_collides(qa, qb, prm.path_collision_steps)[0]: return False
    return True

def _try_via(blocked, q_cur, prm, b_cur):
    """Per i candidati con percorso diretto bloccato cerca un passaggio intermedio tra prm.via_configs.
    Restituisce (candidato, q finale, q via) oppure None. Prima i candidati sul ramo corrente e di costo minore,
    per ognuno i passaggi con la distanza totale nei giunti minore. Il primo tratto (q_cur -> via) non dipende dal
    candidato: si calcola una volta sola. Si ferma allo scadere di prm.via_deadline."""
    cm = prm.collision
    vias = [np.asarray(v, float) for v in prm.via_configs]
    if cm is not None: vias = [v for v in vias if not cm.collides(v)]
    if not vias: return None
    leg1 = {}
    for v in sorted(blocked, key=lambda b: (b[2] != b_cur, b[0]))[:prm.via_max_candidates]:
        q = v[4]
        near = sorted(range(len(vias)), key=lambda i: np.linalg.norm(vias[i] - q_cur) + np.linalg.norm(vias[i] - q))
        for i in near[:prm.via_max_tries]:
            if prm.via_deadline is not None and time.monotonic() > prm.via_deadline: return None
            qv = vias[i]
            q2 = unwrap_to(q, qv, prm.joint_limit)       # stessa posa, equivalente piu' vicino al passaggio (niente giri inutili)
            if np.any(np.abs(q2) > prm.joint_limit - prm.limit_margin): continue
            if i not in leg1: leg1[i] = _seg_free(q_cur, qv, prm)
            if leg1[i] and _seg_free(qv, q2, prm):
                return v, q2, qv
    return None

def _q_valid(q, prm):
    """Configurazione ammessa: entro i limiti (con margine), sopra z_min e senza collisioni."""
    if np.any(np.abs(q) > prm.joint_limit - prm.limit_margin): return False
    if prm.z_min is not None and any(p[2] < prm.z_min for p in joint_positions(q)): return False
    cm = prm.collision
    return cm is None or not cm.collides(q)

def plan_rrt(q_start, q_goal, prm, deadline=None, max_iter=600, seed=0):
    """RRT-Connect nello spazio dei giunti da q_start a q_goal. Un tratto e' ammesso se _seg_free (collisioni con
    margine e manipolabilita' non sotto min(w_min, w di partenza)). Restituisce la lista di configurazioni da
    raggiungere in ordine (l'ultima e' q_goal), accorciata, oppure None se non trova un percorso entro il tempo/le
    iterazioni. Il seme e' fisso: a parita' di mondo il risultato e' ripetibile."""
    q_start = np.asarray(q_start, float); q_goal = np.asarray(q_goal, float)
    rng = np.random.default_rng(seed)
    lim = prm.joint_limit - prm.limit_margin
    lo = np.maximum(np.minimum(q_start, q_goal) - 1.0, -lim); hi = np.minimum(np.maximum(q_start, q_goal) + 1.0, lim)
    step = math.radians(prm.rrt_step_deg)
    Ta = [(q_start, -1)]; Tb = [(q_goal, -1)]
    def extend(T, q, grow):
        i = int(np.argmin([np.linalg.norm(n[0] - q) for n in T])); a = T[i][0]; d = q - a; L = float(np.linalg.norm(d))
        if L < 1e-9: return "reached", i
        qn = q if L <= step else a + d * (step / L)
        ok = _seg_free(a, qn, prm) if grow else _seg_free(qn, a, prm)
        if not ok: return "trapped", i
        T.append((qn, i)); return ("reached" if L <= step else "advanced"), len(T) - 1
    def chain(T, i):
        out = []
        while i != -1: out.append(T[i][0]); i = T[i][1]
        return out
    swap = False
    for _ in range(max_iter):
        if deadline is not None and time.monotonic() > deadline: return None
        qr = rng.uniform(lo, hi) if rng.random() > 0.15 else (q_goal if not swap else q_start)
        A, Bt = (Tb, Ta) if swap else (Ta, Tb)
        r, ia = extend(A, qr, not swap)
        if r != "trapped":
            qa = A[ia][0]
            while True:
                if deadline is not None and time.monotonic() > deadline: return None
                r2, ib = extend(Bt, qa, swap)
                if r2 != "advanced": break
            if r2 == "reached":
                path = (chain(Ta, ib)[::-1] + chain(Tb, ia)) if swap else (chain(Ta, ia)[::-1] + chain(Tb, ib))   # q_start ... q_goal
                return _shortcut(path, prm, deadline)[1:]
        swap = not swap
    return None

def _shortcut(path, prm, deadline, tries=30, seed=1):
    """Accorcia il percorso saltando configurazioni intermedie quando il tratto diretto e' libero."""
    rng = np.random.default_rng(seed); p = [np.asarray(q, float) for q in path]
    for _ in range(tries):
        if len(p) <= 2 or (deadline is not None and time.monotonic() > deadline): break
        i = int(rng.integers(0, len(p) - 2)); j = int(rng.integers(i + 2, len(p)))
        if _seg_free(p[i], p[j], prm): p = p[:i + 1] + p[j:]
    return p

def select_config(T_cam_target, q_cur, prm: Params = Params()):
    """Sceglie la configurazione per la posa T_cam_target (camera in base_link), partendo da q_cur.

    1) soluzioni IK  -> 2) vincoli duri (limiti, ostacoli, w >= w_min, percorso)  -> 3) preferenza per
    il ramo corrente  -> 4) costo alpha*(1-w/w_ref) + beta*|q-q_cur|^2 (giunti pesati ugualmente).
    5) se il percorso diretto verso ogni candidato e' bloccato (collisione o singolarita') e ci sono prm.via_configs,
    si prova un passaggio intermedio (due tratti lineari nei giunti, entrambi controllati).

    Lo stato di un rifiuto e' la causa piu' frequente tra gli scarti del PRIMO roll (0 = camera dritta): i roll
    senza soluzione IK non devono coprire il motivo vero (prima dava 'fuori portata' anche quando a roll 0
    il problema era il percorso). I conteggi di tutti i roll restano in reasons.
    """
    q_cur = np.asarray(q_cur, float); b_cur = branch(q_cur); w_cur = manipulability(q_cur)
    cm = prm.collision
    reasons = dict.fromkeys(_CAUSES, 0); by_roll = {}; detail = []
    def rej(roll, cause, note=""):
        reasons[cause] += 1
        by_roll.setdefault(round(float(roll), 6), dict.fromkeys(_CAUSES, 0))[cause] += 1
        if note and len(detail) < 24: detail.append(f"roll {math.degrees(roll):+.0f} {cause}: {note}")
    valid, blocked = [], []
    for roll in prm.roll_candidates:
        sols = ik_cam(_rolled(T_cam_target, roll))
        if not sols: rej(roll, "fuori portata", "nessuna soluzione IK"); continue
        for q0 in sols:
            q = unwrap_to(q0, q_cur, prm.joint_limit); tag = _bstr(branch(q))
            if np.any(np.abs(q) > prm.joint_limit - prm.limit_margin): rej(roll, "fuori limiti", tag); continue
            if prm.z_min is not None and any(p[2] < prm.z_min for p in joint_positions(q)):
                rej(roll, "ostacolo", f"{tag} sotto z_min"); continue
            if cm is not None:
                c, who = cm.min_clearance(q, detail=True)
                if c < cm.margin: rej(roll, "ostacolo", f"{tag} posa a {1000 * c:.0f} mm ({who})"); continue
            w = manipulability(q)
            if w < prm.w_min: rej(roll, "quasi singolare", f"{tag} w={w:.3f}"); continue
            cost = prm.alpha * (1 - min(w / prm.w_ref, 1.0)) + prm.beta * float(np.sum((q - q_cur) ** 2))
            cand = (cost, w, branch(q), roll, q)
            # il percorso non deve peggiorare la manovrabilita' rispetto alla partenza: se si parte gia'
            # sotto w_min (posa precedente poco manovrabile) si richiede solo di non scendere ancora
            if prm.check_path and path_min_w(q_cur, q, prm.path_steps) < min(prm.w_min, w_cur) - 1e-3:
                rej(roll, "percorso singolare", f"{tag} w={w:.3f}"); blocked.append(cand); continue
            valid.append(cand)
    pool = [v for v in valid if v[2] == b_cur] if prm.same_branch_first else []
    pool = pool or valid
    # ordine di preferenza; il controllo di collisione sul percorso (costoso) si fa solo sui migliori
    order = sorted(pool, key=lambda v: v[0]) + sorted([v for v in valid if v not in pool], key=lambda v: v[0])
    best = None; path = None; via = False
    for v in order:
        if cm is not None and prm.check_path:
            hit, s = cm.path_collides(q_cur, v[4], prm.path_collision_steps)
            if hit:
                c, who = cm.min_clearance((1 - s) * q_cur + s * v[4], detail=True)
                rej(v[3], "ostacolo", f"{_bstr(v[2])} percorso a {1000 * c:.0f} mm ({who}) al {100 * s:.0f}%")
                blocked.append(v); continue
        best, path = v, [v[4]]; break
    if best is None and prm.check_path and prm.via_configs and blocked:
        res = _try_via(blocked, q_cur, prm, b_cur)
        if res is not None:
            v, q2, qv = res
            best, path, via = (v[0], v[1], v[2], v[3], q2), [qv, q2], True
            detail.insert(0, f"percorso diretto bloccato: passaggio da q1={math.degrees(qv[0]):+.0f} deg {_bstr(branch(qv))}")
    if best is None and prm.check_path and prm.use_rrt and blocked:
        for v in sorted(blocked, key=lambda b: (b[2] != b_cur, b[0]))[:prm.rrt_max_candidates]:
            if prm.rrt_deadline is not None and time.monotonic() > prm.rrt_deadline: break
            pth = plan_rrt(q_cur, v[4], prm, prm.rrt_deadline)
            if pth:
                best, path, via = v, pth, True
                detail.insert(0, f"percorso diretto bloccato: pianificatore RRT, {len(pth)} tratti")
                break
    if best is None:
        r0 = by_roll.get(round(float(prm.roll_candidates[0]), 6), {})
        pool_r = r0 if any(r0.values()) else reasons
        cause = max(pool_r, key=pool_r.get) if any(pool_r.values()) else "fuori portata"
        return Selection(status=cause, reasons=reasons, reasons0=dict(r0), detail=detail)
    return Selection("ok", best[4], best[1], best[2], best[0], best[3], sorted(valid, key=lambda v: v[0]), reasons,
                     path=path, via=via, reasons0=dict(by_roll.get(round(float(prm.roll_candidates[0]), 6), {})), detail=detail)

def joint_waypoints(q_from, q_to, step_deg=15.0):
    """Pose della camera (4x4, base_link) lungo il percorso lineare in giunti, da usare come pose
    intermedie del CLIK: il robot resta vicino al percorso e quindi sul ramo scelto. L'ultima e' FK(q_to)."""
    q_from, q_to = np.asarray(q_from, float), np.asarray(q_to, float)
    n = max(1, int(math.ceil(np.max(np.abs(q_to - q_from)) / math.radians(step_deg))))
    return [fk_cam((1 - s) * q_from + s * q_to) for s in np.linspace(0, 1, n + 1)[1:]]

def joint_waypoints_path(q_from, qs, step_deg=15.0):
    """Come joint_waypoints, per un percorso a piu' tratti q_from -> qs[0] -> qs[1] ... (es. sel.path con un passaggio
    intermedio). L'ultima posa e' FK(qs[-1])."""
    out = []; a = np.asarray(q_from, float)
    for b in qs:
        b = np.asarray(b, float)
        out += joint_waypoints(a, b, step_deg); a = b
    return out


def joint_waypoints_q(q_from, qs, step_deg=15.0):
    """Le stesse tappe di joint_waypoints_path, ma come configurazioni dei giunti invece che pose della camera
    (servono al ricontrollo del percorso residuo mentre il braccio si muove). Stessa lunghezza e ordine."""
    out = []; a = np.asarray(q_from, float)
    for b in qs:
        b = np.asarray(b, float)
        n = max(1, int(math.ceil(np.max(np.abs(b - a)) / math.radians(step_deg))))
        out += [(1 - t) * a + t * b for t in np.linspace(0, 1, n + 1)[1:]]; a = b
    return out


def _rotvec(R):
    c = max(-1.0, min(1.0, (np.trace(R) - 1) / 2)); a = math.acos(c)
    if a < 1e-9: return np.zeros(3)
    if abs(a - pi) < 1e-6:
        w, V = np.linalg.eigh((R + R.T) / 2); ax = V[:, np.argmax(w)]; return ax * a
    ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * sin(a)); return ax * a

def _expm_rot(w):
    a = float(np.linalg.norm(w))
    if a < 1e-12: return np.eye(3)
    k = w / a; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + sin(a) * K + (1 - cos(a)) * (K @ K)

def cartesian_path_q(q_start, T_target, steps=24, max_jump=math.radians(35), joint_limit=2 * pi):
    """Simula il percorso del CLIK quando riceve la posa T_target (camera in base_link): retta in posizione, interpolazione
    dell'orientamento, e a ogni passo la soluzione IK piu' vicina alla precedente (il CLIK e' locale e segue il ramo).
    Restituisce la lista delle configurazioni (da q_start escluso a T_target incluso), oppure None se in un punto non c'e'
    soluzione, un giunto salta piu' di max_jump o si esce dai limiti: in quel caso il percorso non e' simulabile."""
    q_prev = np.asarray(q_start, float); T0 = fk_cam(q_prev)
    p0, p1 = T0[:3, 3], np.asarray(T_target, float)[:3, 3]
    w = _rotvec(T0[:3, :3].T @ np.asarray(T_target, float)[:3, :3]); out = []
    for t in np.linspace(0, 1, steps + 1)[1:]:
        T = np.eye(4); T[:3, :3] = T0[:3, :3] @ _expm_rot(w * t); T[:3, 3] = (1 - t) * p0 + t * p1
        sols = ik_cam(T)
        if not sols: return None
        qs = [unwrap_to(x, q_prev, joint_limit) for x in sols]
        q = min(qs, key=lambda x: float(np.linalg.norm(x - q_prev)))
        if np.max(np.abs(q - q_prev)) > max_jump or np.any(np.abs(q) > joint_limit): return None
        out.append(q); q_prev = q
    return out

def chain_hit(cm, q_start, qs, margin=None):
    """Controlla la catena q_start -> qs[0] -> qs[1] ... contro il modello di collisione, con la stessa soglia di path_collides
    (il margine, ma non sopra la distanza di partenza meno 2 mm). Restituisce None se libera, altrimenti
    (distanza [m], link critico, posizione nella catena 0..1)."""
    m = cm.margin if margin is None else margin
    thr = min(m, cm.min_clearance(np.asarray(q_start, float)) - 0.002)
    a = np.asarray(q_start, float); n = len(qs)
    for k, b in enumerate(qs):
        b = np.asarray(b, float)
        for t in (0.34, 0.67, 1.0):
            q = (1 - t) * a + t * b
            if cm.min_clearance(q) < thr:
                c, who = cm.min_clearance(q, detail=True); return c, who, (k + t) / n
        a = b
    return None