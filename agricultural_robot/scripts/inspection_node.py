#!/usr/bin/env python3
"""
inspection_node: ispezione automatica di piu' marker ArUco (mese 3).

Fasi
  1. MAPPATURA   giro di scansione: la camera viene portata a scan_radius dall'asse della base e a
                 quota scan_height, con l'orientamento iniziale, e poi ruotata attorno all'asse Z
                 della base (angoli scan_angles_deg); a ogni posa si raccolgono le rilevazioni e si
                 salva la posizione di ogni marker in base_link.
  2. CLASSIFICA  marker visti almeno min_detections volte; raggiungibile se la posa di foto della
                 camera (marker + standoff, perpendicolare) ha una configurazione IK valida (ur5e_select:
                 w >= sel_w_min, giunti nei limiti, sopra il piano della base); senza il modulo,
                 distanza dalla spalla <= max_reach.
  3. VISITA      dal piu' vicino al successivo piu' vicino; per ognuno avvicinamento a raffinamenti
                 successivi (approach_distances), con una nuova stima del marker a ogni tappa.
  4. VERIFICA    da fermo: il marker deve essere a standoff sull'asse ottico e perpendicolare;
                 altrimenti correzione (max_corrections). Poi FOTO.
                 Nota: vista quasi frontale, l'inclinazione stimata da un solo marker ha un errore
                 di 6-8 gradi (ambiguita' della posa planare, IPPE); da 30 gradi di obliquita'
                 scende sotto 1 grado. Per questo, prima della foto, la camera osserva il marker da
                 due VISTE OBLIQUE (oblique_angles_deg, ruotando attorno alla verticale passante per
                 il marker) e la normale si stima solo dalle osservazioni con angolo di vista
                 >= min_view_angle_deg. La vista frontale corregge solo la posizione. Se e' noto il
                 ground truth (gt_markers), il rapporto riporta anche l'errore vero.
  5. RAPPORTO    CSV con esito, errori finali e percorso della foto; ritorno alla posa
                 iniziale (se raggiungibile; altrimenti alla prima posa di scansione).

Ingressi : /aruco/markers (aruco_msgs/MarkerArray, pose nel frame ottico), TF, /zed/left/image,
           /obstacles/points (PointCloud2 in base_link da obstacle_map_node.py, se use_pointcloud)
Uscite   : /clik/target_pose (PoseStamped in base_link), /inspection/state (String), foto + CSV
"""

import csv
import math
import os
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

try:   # selezione della configurazione IK (ur5e_select.py, stessa cartella)
    from ur5e_select import (Params as SelParams, select_config, joint_waypoints, joint_waypoints_path, joint_waypoints_q,
                             fk_cam, cartesian_path_q, chain_hit)
except ImportError:   # modulo assente: si torna al controllo sulla sola distanza dalla spalla
    select_config = None

try:   # modello di collisione (ur5e_collision.py + ur5e_zed_points.npy, stessa cartella)
    from ur5e_collision import CollisionModel, Sign, boxes_from_list, CloudObstacle
except ImportError:
    CollisionModel = None
    CloudObstacle = None

# ===================================================================================
# Geometria (numpy, senza ROS): trasformazioni omogenee 4x4 e quaternioni (x, y, z, w)
# ===================================================================================


def quat_to_mat(x, y, z, w):
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat_to_quat(R):
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = 0.5 / math.sqrt(tr + 1.0)
        return ((R[2, 1] - R[1, 2]) * s, (R[0, 2] - R[2, 0]) * s, (R[1, 0] - R[0, 1]) * s, 0.25 / s)
    if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        return (0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s)
    if R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        return ((R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s)
    s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
    return ((R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s, (R[1, 0] - R[0, 1]) / s)


def make_T(R, p):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def inv_T(T):
    R, p = T[:3, :3], T[:3, 3]
    return make_T(R.T, -R.T @ p)


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rot_angle(R):
    """Angolo della rotazione R (rad)."""
    return math.acos(max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0)))


def mean_pose(Ts):
    """Media di pose vicine: posizione media, quaternioni sommati nello stesso emisfero."""
    p = np.mean([T[:3, 3] for T in Ts], axis=0)
    q0 = np.array(mat_to_quat(Ts[0][:3, :3]))
    acc = np.zeros(4)
    for T in Ts:
        q = np.array(mat_to_quat(T[:3, :3]))
        acc += q if np.dot(q, q0) >= 0 else -q
    return make_T(quat_to_mat(*(acc / np.linalg.norm(acc))), p)


def derotate_image(img, roll_deg):
    """Raddrizza un'immagine presa con la camera ruotata di roll_deg attorno all'asse ottico (rotazione positiva =
    verso il basso a destra, come R @ Rz(roll)): la scena appare ruotata di roll_deg in senso antiorario, quindi si
    ruota in senso orario (OpenCV: angolo positivo = antiorario). La tela si allarga, nulla viene tagliato."""
    import cv2
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -float(roll_deg), 1.0)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(round(h * s + w * c)), int(round(h * c + w * s))
    M[0, 2] += nw / 2.0 - w / 2.0
    M[1, 2] += nh / 2.0 - h / 2.0
    return cv2.warpAffine(img, M, (nw, nh))


# ===================================================================================
# Logica dell'ispezione (senza ROS: le funzioni di I/O sono iniettate)
# ===================================================================================

@dataclass
class MarkerRecord:
    marker_id: int
    obs: list = field(default_factory=list)       # pose T_base_M osservate in mappatura
    status: str = "da visitare"
    reach: float = float("nan")
    est: np.ndarray = None                         # stima corrente T_base_M
    pos_err_mm: float = float("nan")
    lat_err_mm: float = float("nan")
    dist_m: float = float("nan")
    ang_err_deg: float = float("nan")
    refinements: int = 0
    corrections: int = 0
    photo: str = ""
    pool: list = field(default_factory=list)      # (T_base_M, angolo di vista [deg], stereo vicina)
    oblique_done: bool = False
    oblique_obs: int = 0
    obs_moving: int = 0                            # osservazioni aggiunte da rilevazioni in movimento (scansione)
    stereo_obs: int = 0                            # pose stereo vicine usate per la normale
    gt: dict = field(default_factory=dict)         # errori rispetto al ground truth
    retried: bool = False                          # gia' ritentato dopo il rientro neutro (un solo ritentativo)
    roll_deg: float = 0.0                          # roll della camera alla foto (0 = dritta)


class InspectionLogic:
    """Macchina a stati dell'ispezione. tick() va chiamato periodicamente (es. 20 Hz)."""

    def __init__(self, p, io):
        self.p = p
        self.io = io            # now(), cam_pose(), send_target(T), save_photo(name), log(msg), state(msg)
        self.state = "INIT"
        self.t_state = 0.0
        self.markers = {}
        self.dets = []          # rilevazioni recenti: (t, id, T_base_M, T_cam_M)
        self.home = None
        self.target = None
        self.scan_targets = []
        self.scan_idx = 0
        self.queue = []
        self.current = None
        self.stages = []
        self.stage_idx = 0
        self.stable_since = None
        self.report_rows = []
        self.waypoints = []
        self.current_wp = None
        self.t_sent = 0.0
        self.last_cam = None
        self.wind = 0.0         # rotazione attorno alla base accumulata dall'inizio [rad]
        self.obl_targets = []
        self.obl_idx = 0
        # id visti in QUALSIASI stato (anche con il braccio in movimento): id -> [n, somma posizioni].
        # Servono solo a segnalare nel rapporto i marker mai confermati dalla mappatura (vista in
        # sosta); non entrano mai nella mappa ne' nella stima delle pose.
        self.seen = {}
        # rilevazioni fatte durante SCAN_MOVE (braccio in movimento): id -> ultime N tuple di dets.
        # Entrano in mappa SOLO se le osservazioni in sosta sono meno di min_detections (vedi _merge_moving)
        self.mov = {}
        # diagnosi della normale: una riga per ogni misura (tappe e viste oblique), con gli errori CON SEGNO
        # rispetto al ground truth; scritta in diagnosi_normale.csv a fine ispezione
        self.diag = []
        # configurazioni raggiunte nelle pose di scansione (anello vicino alla base): servono come passaggi
        # intermedi quando il percorso diretto verso un marker e' bloccato (vedi _via_configs)
        self.q_scan = []
        self._last_roll_deg = 0.0      # roll dell'ultima posa inviata (per raddrizzare la foto)
        self._why = None               # ultima Selection (per il log dei motivi di rifiuto)
        self._resync = False           # dopo un tick lungo i timer (t_sent, t_state) si ripartono dal tempo aggiornato
        self._use_via = True
        self._via_deadline = None
        self._use_rrt = False
        self._rrt_deadline = None
        # fase B: ricontrollo del percorso residuo mentre il braccio si muove, e REPLAN
        self._wp_q = []                # configurazioni (giunti) parallele a self.waypoints, per il ricontrollo
        self.current_q = None          # configurazione dell'ultima tappa inviata (parallela a current_wp)
        self._goal_T = None            # posa camera dell'ultimo movimento inviato (per rifare la selezione)
        self._goal_rmax = None
        self._rmax_pending = None
        self._last_q_target0 = None    # giunto 1 del bersaglio dell'ultimo invio (per correggere self.wind dopo un arresto)
        self._replan_n = 0             # REPLAN gia' fatti per il movimento in corso
        self._in_replan = False
        self._replan_from = None       # stato di movimento interrotto dal ricontrollo
        self._map_seen = None          # firma della mappa all'ultimo ricontrollo pulito
        self._recheck_t = -1e9
        self._recheck_gap = 0.0
        self.replans = []              # (marker, stato, esito) per il log finale
        self._scan_visited = set()     # pose di scansione gia' raggiunte (o abbandonate)
        self._scan_attempts = {}       # pose -> tentativi di invio falliti
        self._via_budget_override = None
        self._rc_n, self._rc_sum, self._rc_max = 0, 0.0, 0.0     # statistiche del ricontrollo del percorso residuo
        # basculamento della camera a ogni sosta di scansione (vede gli ostacoli bassi vicini alla base)
        self._sweep_T = None           # posa di scansione appena visitata, base dei basculamenti
        self._sweep_queue = []         # inclinazioni ancora da fare per questa posa [deg]
        self._sweep_done = 0
        self._sweep_skipped = 0

    # ---------------- ingressi ----------------
    def on_detection(self, t, marker_id, T_base_M, T_cam_M, stereo=False):
        """stereo = posa dalla coppia stereo (aruco_detector, confidence 1.0): normale affidabile
        anche in vista frontale, se il marker e' entro stereo_max_dist."""
        self.dets.append((t, marker_id, T_base_M, T_cam_M, bool(stereo)))
        rec = self.seen.setdefault(marker_id, [0, np.zeros(3)])
        rec[0] += 1
        rec[1] = rec[1] + np.asarray(T_base_M)[:3, 3]
        if self.state == "SCAN_MOVE" and self.p["use_moving_detections"]:
            self.mov.setdefault(marker_id, deque(maxlen=200)).append(self.dets[-1])
        horizon = t - 10.0
        if self.dets and self.dets[0][0] < horizon:
            self.dets = [d for d in self.dets if d[0] >= horizon]

    # ---------------- supporto ----------------
    def _goto(self, state):
        self.state = state
        self.t_state = self.io.now()
        self.stable_since = None
        self._meas_cam0 = None          # posa della camera a inizio finestra di misura (controllo della deriva)
        self._meas_retry = 0
        self.io.state(state if self.current is None else f"{state} (marker {self.current.marker_id})")

    def _send(self, T, q_target=None, path=None):
        """Invia il target al CLIK. Con q_target (configurazione scelta da select_config) il percorso
        e' spezzato in pose intermedie lungo la retta nello spazio dei giunti: il CLIK, che e' locale,
        resta cosi' vicino a quel percorso e finisce sul ramo scelto. Il CLIK interpola in linea retta: se il target e' molto
        ruotato attorno alla base rispetto alla camera, il segmento passerebbe vicino al robot.
        In quel caso si inseriscono pose intermedie (il target ruotato attorno a Z della base,
        a passi di al massimo via_step_deg) e solo dopo si va al target."""
        self.stable_since = None
        self.waypoints = []
        self._wp_q = []
        self.current_q = None
        self._c_floor = self._safety_floor()
        self._q_prev = None
        self._goal_T = T
        self._goal_rmax, self._rmax_pending = self._rmax_pending, None
        self._last_q_target0 = None
        self._map_seen = None
        if not self._in_replan:
            self._replan_n = 0
        if q_target is not None and self._sel_enabled():
            q = self.io.joint_pos()
            self.wind += float(q_target[0] - q[0])
            self._last_q_target0 = float(q_target[0])
            # l'ultima posa e' FK(q_target), NON T: T ha il roll della posa voluta (0), mentre la configurazione
            # scelta e controllata (limiti, w, collisioni) puo' avere un roll diverso. Comandando T il CLIK
            # finiva in una configurazione mai controllata (v8: 203 a 47,7 mm invece dei 58,3 mm controllati)
            if path is not None and len(path) > 1:     # percorso con passaggio intermedio: tratti lineari nei giunti
                self.waypoints = list(joint_waypoints_path(q, path, self.p["sel_path_step_deg"]))
                self._wp_q = list(joint_waypoints_q(q, path, self.p["sel_path_step_deg"]))
            else:
                self.waypoints = list(joint_waypoints(q, q_target, self.p["sel_path_step_deg"]))
                self._wp_q = list(joint_waypoints_q(q, [q_target], self.p["sel_path_step_deg"]))
            self.target = self.waypoints[-1]
            self._dispatch()
            return
        cam = self.io.cam_pose()
        if cam is not None:
            a0 = math.atan2(cam[1, 3], cam[0, 3])
            a1 = math.atan2(T[1, 3], T[0, 3])
            da = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
            # Avvolgimento: la base non deve accumulare giri nello stesso verso (il giunto della
            # spalla ha un limite di +-360 gradi). Si tiene conto della rotazione totale rispetto
            # all'inizio e, se il verso piu' breve la porterebbe oltre max_wind_deg, si gira
            # dall'altra parte.
            lim = math.radians(self.p["max_wind_deg"])
            # le piccole correzioni (meno di un passo via_step_deg) non devono mai invertire il verso:
            # con la rotazione accumulata oltre max_wind_deg una correzione di pochi mm faceva fare un
            # giro completo all'indietro (6 pose a 60 gradi, 40 s)
            if abs(da) >= math.radians(self.p["via_step_deg"]) and abs(self.wind + da) > lim:
                alt = da - math.copysign(2 * math.pi, da)
                if abs(self.wind + alt) < abs(self.wind + da):
                    da = alt
            self.wind += da
            # pose intermedie: il TARGET ruotato all'indietro verso la posizione di partenza
            # (stessa distanza e quota del target, quindi raggiungibili come il target)
            n = int(math.ceil(abs(da) / math.radians(self.p["via_step_deg"])))
            for k in range(1, n):
                self.waypoints.append(make_T(rot_z(-da * (n - k) / n), [0, 0, 0]) @ T)
        self.waypoints.append(T)
        self.target = T
        self._dispatch()

    def _dispatch(self):
        self.current_wp = self.waypoints.pop(0)
        self.current_q = self._wp_q.pop(0) if len(self._wp_q) == len(self.waypoints) + 1 else None
        self.t_sent = self.io.now()
        self.io.send_target(self.current_wp)

    def _motion_timed_out(self):
        if self.io.now() - self.t_sent <= self.p["motion_timeout"]:
            return False
        cam = self.io.cam_pose()
        if cam is not None and self.target is not None:
            dp = 1000 * np.linalg.norm(cam[:3, 3] - self.target[:3, 3])
            da = math.degrees(rot_angle(cam[:3, :3].T @ self.target[:3, :3]))
            self.io.log(f"Timeout: target {np.round(self.target[:3, 3], 3)} (asse ottico "
                        f"{np.round(self.target[:3, 2], 2)}), camera {np.round(cam[:3, 3], 3)}; "
                        f"scarto {dp:.0f} mm, {da:.1f} deg; tolleranze {1000 * self.p['arrive_pos_tol']:.0f} mm, "
                        f"{self.p['arrive_ang_tol_deg']:.0f} deg")
        return True

    def _arrived(self):
        """La camera reale (TF) ha raggiunto il target ed e' ferma da arrive_stable secondi."""
        cam = self.io.cam_pose()
        if cam is None or self.target is None:
            return False
        if self.waypoints:     # posa intermedia: basta passarci vicino, poi la successiva
            if np.linalg.norm(cam[:3, 3] - self.current_wp[:3, 3]) < self.p["via_tol"]:
                self._dispatch()
            return False
        # arrivato = vicino al target (tolleranza larga) E fermo (velocita' della camera ~ 0).
        # L'errore fine non si giudica qui ma nella verifica visiva sul marker.
        dp = np.linalg.norm(cam[:3, 3] - self.target[:3, 3])
        da = math.degrees(rot_angle(cam[:3, :3].T @ self.target[:3, :3]))
        now = self.io.now()
        moving = True
        if self.last_cam is not None and now > self.last_cam[0]:
            v = np.linalg.norm(cam[:3, 3] - self.last_cam[1][:3, 3]) / (now - self.last_cam[0])
            moving = v > self.p["still_vel"]
        self.last_cam = (now, cam)
        started = now - self.t_sent >= self.p["min_motion_time"]   # il quintico dura almeno 1 s
        if started and dp < self.p["arrive_pos_tol"] and da < self.p["arrive_ang_tol_deg"] and not moving:
            if self.stable_since is None:
                self.stable_since = now
            return now - self.stable_since >= self.p["arrive_stable"]
        self.stable_since = None
        return False

    def _timed_out(self, limit):
        return self.io.now() - self.t_state > limit

    def _recent(self, marker_id, since):
        return [d for d in self.dets if d[1] == marker_id and d[0] >= since]

    def _photo_pose(self, T_base_M, d):
        """Posa desiderata della camera: d metri davanti al marker, perpendicolare."""
        R_M_C = quat_to_mat(*self.p["standoff_quat"])
        return T_base_M @ make_T(R_M_C, [0.0, 0.0, d])

    def _reach(self, T):
        shoulder = np.array([0.0, 0.0, self.p["shoulder_height"]])
        return float(np.linalg.norm(T[:3, 3] - shoulder))

    # ---------------- selezione della configurazione ----------------
    def _sel_enabled(self):
        joint_pos = getattr(self.io, "joint_pos", None)
        return (select_config is not None and self.p.get("use_ik_selection", False)
                and joint_pos is not None and joint_pos() is not None)

    def _prm(self, path, rmax=None):
        # roll provati: 0, +-30, ... fino a +-rmax (>= 180 = giro completo). Di norma (scansione, tappe, foto,
        # correzioni, ritorno) rmax = sel_roll_stage_max_deg = 0: camera dritta. Solo le viste oblique usano sel_roll_max_deg
        stage = rmax is None
        rmax = int(self.p["sel_roll_stage_max_deg"] if stage else rmax)
        if not self.p["sel_roll_search"] or rmax <= 0:
            rolls = (0.0,)
        elif rmax >= 180:
            rolls = tuple(math.radians(r) for r in range(0, 360, 30))
        else:
            rolls = (0.0,) + tuple(math.radians(sg * r) for r in range(30, rmax + 1, 30) for sg in (1, -1))
        return SelParams(collision=self._coll_model(),
                         w_min=min(self.p["sel_w_min"], self.p["sel_w_min_upright"]) if (stage and rmax <= 0) else self.p["sel_w_min"],
                         z_min=self.p["sel_z_min"],
                         alpha=self.p["sel_alpha"], beta=self.p["sel_beta"], w_ref=self.p["sel_w_ref"],
                         limit_margin=math.radians(self.p["sel_limit_margin_deg"]),
                         roll_candidates=rolls, check_path=path,
                         path_collision_steps=int(self.p["path_check_steps"]),
                         via_configs=self._via_configs() if (path and self._use_via) else (),
                         via_max_candidates=int(self.p["via_max_candidates"]),
                         via_max_tries=int(self.p["via_max_tries"]),
                         via_deadline=self._via_deadline,
                         use_rrt=bool(path and self._use_rrt), rrt_deadline=self._rrt_deadline,
                         rrt_max_candidates=int(self.p["rrt_max_candidates"]),
                         rrt_step_deg=float(self.p["rrt_step_deg"]))

    def _via_configs(self):
        """Configurazioni di passaggio per i percorsi bloccati: quella iniziale e quelle delle pose di scansione
        (anello a scan_radius, vicino alla base e lontano dagli ostacoli esterni). Ognuna viene ricontrollata
        contro il modello attuale (collisioni) prima dell'uso."""
        if not self.p.get("use_via", True):
            return ()
        out = []
        q0 = getattr(self, "q_home", None)
        if q0 is not None:
            out.append(np.asarray(q0, float))
        out.extend(np.asarray(q, float) for q in self.q_scan)
        return tuple(out)

    @staticmethod
    def _fmt_sel(sel):
        """Motivo leggibile di un rifiuto: scarti del roll 0 (decidono lo stato), conteggi di tutti i roll,
        primi dettagli (ramo, distanza, link critico)."""
        if sel is None:
            return ""
        r0 = {k: v for k, v in (getattr(sel, "reasons0", None) or {}).items() if v}
        allr = {k: v for k, v in (sel.reasons or {}).items() if v}
        det = (getattr(sel, "detail", None) or [])[:4]
        return f"roll 0: {r0 or 'nessun candidato'}; tutti i roll: {allr}" + ("; es.: " + " | ".join(det) if det else "")

    def _note_sel(self, what, sel):
        """Ricorda il roll scelto e segnala nel log un percorso con passaggio intermedio."""
        self._last_roll_deg = math.degrees(sel.roll)
        if getattr(sel, "via", False):
            self.io.log(f"{what}: percorso diretto bloccato, passo da una configurazione intermedia "
                        f"(q1 {math.degrees(sel.path[0][0]):+.0f} deg)")

    # ---------------- collisioni (camera, polso, avambraccio, suolo, cartelli) ----------------
    def _coll_model(self):
        """Modello di collisione del braccio con la ZED (None se spento o modulo assente)."""
        if CollisionModel is None or not self.p.get("use_collision", False):
            return None
        if getattr(self, "_coll", None) is None:
            self._coll = CollisionModel(margin=float(self.p["collision_margin"]),
                                        boxes=boxes_from_list(self.p.get("obstacle_boxes")),
                                        ground_z=float(self.p.get("collision_ground_z", 0.0)))
            if self._coll.boxes:
                self.io.log(f"Ostacoli statici: {len(self._coll.boxes)} scatole inserite a mano")
        return self._coll

    def _update_signs(self):
        """Cartelli dei marker mappati come ostacoli: palo, tabella e basetta come in model.sdf.
        La normale del marker punta verso la camera: n = (-cos yaw, -sin yaw) -> yaw del modello."""
        cm = self._coll_model()
        if cm is None:
            return
        signs = []
        for m in self.markers.values():
            if m.est is None:
                continue
            n = m.est[:3, 2]
            yaw = math.atan2(-n[1], -n[0])
            c = m.est[:3, 3]
            # quota del cartello = quota del centro del marker stimato (palo e cartello arrivano li', come in model.sdf);
            # il default di Sign (0.75) vale solo per i vecchi marker a 0.75 m
            zc = min(max(float(c[2]), 0.20), 1.50) if self.p.get("sign_height_from_marker", True) else 0.75
            signs.append(Sign(x=float(c[0] + 0.016 * math.cos(yaw)), y=float(c[1] + 0.016 * math.sin(yaw)), yaw=yaw,
                              pole_h=zc, board_z=zc))
        cm.set_signs(signs)

    def _refresh_cloud(self):
        """Porta la mappa di ostacoli piu' recente (nuvola di punti) nel modello di collisione.
        L'albero KD si ricostruisce solo quando arriva una mappa nuova."""
        if not self.p.get("use_pointcloud", False) or CloudObstacle is None:
            return
        cm = self._coll_model()
        get = getattr(self.io, "cloud_map", None)
        if cm is None or get is None:
            return
        got = get()
        if got is None or got[1] == getattr(self, "_cloud_ver", None):
            return
        pts, self._cloud_ver = got
        cm.set_cloud(CloudObstacle(pts, self.p["cloud_voxel"]))
        self._cloud_n = len(pts)


    # ---------------- sicurezza: invio controllato, monitor, arresto ----------------
    def _send_checked(self, T, what, allow_cartesian=False):
        """Invia T solo se esiste una configurazione valida e il percorso nei giunti e' libero
        (collisioni con margine, limiti, singolarita'). Restituisce True se inviato.
        allow_cartesian: se solo la singolarita' del percorso impedisce l'invio (es. partenza con il
        braccio verticale) ma posa e percorso senza collisioni sono validi, si usa il vecchio
        percorso cartesiano; in quel caso il percorso eseguito non e' quello controllato e fa fede il monitor."""
        sel = self._select(T, path=True)
        if sel is None:
            self._send(T)
            return True
        if sel.status == "ok":
            self._note_sel(what, sel)
            self._send(T, q_target=sel.q, path=sel.path)
            return True
        if allow_cartesian and sel.status == "percorso singolare":
            s2 = self._select(T, path=False)
            cm = self._coll_model()
            if s2 is not None and s2.status == "ok":
                # il percorso eseguito dal CLIK e' la retta cartesiana, NON la retta nei giunti: si simula (IK passo per
                # passo sul ramo corrente) e si controllano le collisioni lungo quello
                q0 = self.io.joint_pos()
                qs = cartesian_path_q(q0, T, steps=int(self.p["path_check_steps"]) * 2) if cm is not None else None
                if qs is not None:
                    hit = chain_hit(cm, q0, qs)
                    if hit is None:
                        self.io.log(f"{what}: percorso in giunti singolare, uso il percorso cartesiano (controllato senza collisioni)")
                        self._send(T)
                        return True
                    self.io.log(f"{what}: percorso cartesiano non libero ({1000 * hit[0]:.0f} mm, {hit[1]}, al {100 * hit[2]:.0f}%)")
                elif cm is None or not cm.path_collides(q0, s2.q, 24)[0]:
                    self.io.log(f"{what}: percorso in giunti singolare, uso il percorso cartesiano (non simulabile: "
                                "controllato solo nei giunti)")
                    self._send(T)
                    return True
        self.io.log(f"{what}: NON eseguita ({sel.status}); {self._fmt_sel(sel)}")
        return False

    def _clearance_now(self):
        cm, q = self._coll_model(), self.io.joint_pos()
        if cm is None or q is None:
            return None
        return cm.min_clearance(q, detail=True)

    def _safety_floor(self):
        """Soglia di arresto: safety_stop_margin, ma non sopra (distanza alla partenza - 3 mm), cosi'
        un braccio fermo vicino a un ostacolo puo' sempre uscire (come in path_collides)."""
        r = self._clearance_now()
        thr = float(self.p["safety_stop_margin"])
        return thr if r is None else min(thr, r[0] - 0.003)

    def _safety_check(self):
        """Monitor a runtime, a ogni ciclo con il braccio in movimento. Restituisce True se ha fermato il braccio."""
        if not self.p.get("safety_monitor", True) or self.state in ("INIT", "DONE", "SAFE_STOP"):
            return False
        q = self.io.joint_pos()
        if q is None:
            return False
        now = self.io.now()
        age = getattr(self.io, "joint_age", lambda: None)()
        if age is not None and age > self.p["joint_timeout"]:
            self._safe_stop(f"/joint_states fermo da {age:.1f} s")
            return True
        if self._track_check(q, now):
            return True
        if self.p.get("use_pointcloud", False) and self.p.get("cloud_required", False):
            cage = getattr(self.io, "cloud_age", lambda: None)()
            if cage is not None and cage > self.p["cloud_max_age_s"]:
                self._safe_stop(f"mappa ostacoli ferma da {cage:.1f} s (nuvola assente o nodo fermo)")
                return True
        cm = self._coll_model()
        if cm is None:
            return False
        c, who = cm.min_clearance(q, detail=True)
        floor = getattr(self, "_c_floor", float(self.p["safety_stop_margin"]))
        self._c_min_run = min(getattr(self, "_c_min_run", 1e9), c)
        prev = getattr(self, "_q_prev", None)
        self._q_prev = (now, q.copy())
        if c < floor:
            self._safe_stop(f"distanza {1000 * c:.1f} mm ({who}) sotto la soglia {1000 * floor:.1f} mm")
            return True
        if prev is not None and self.p["safety_lookahead_s"] > 0 and now - prev[0] > 1e-3:
            v = (q - prev[1]) / (now - prev[0])
            qp = q + v * self.p["safety_lookahead_s"]
            cp, whop = cm.min_clearance(qp, detail=True)
            if cp < floor and cp < c:
                self._safe_stop(f"posa prevista tra {self.p['safety_lookahead_s']:.2f} s a {1000 * cp:.1f} mm ({whop}), "
                                f"soglia {1000 * floor:.1f} mm")
                return True
        return False

    def _track_check(self, q, now):
        """Controllo di inseguimento: scarto tra il comando di posizione dei giunti (uscita del CLIK) e la posizione
        reale. Se un giunto resta a piu' di track_stop_rad dal comando per track_stop_time, il braccio e' bloccato
        o ha urtato: arresto di sicurezza. Lo scarto massimo viene registrato per tarare la soglia."""
        if not self.p.get("track_monitor", True):
            return False
        jc = getattr(self.io, "joint_cmd", lambda: None)()
        if jc is None:
            return False
        qc, age = jc
        if age > 0.5:                 # comando non piu' aggiornato: non confrontabile
            return False
        d = np.abs((np.asarray(qc) - q + math.pi) % (2 * math.pi) - math.pi)
        j = int(np.argmax(d))
        e = float(d[j])
        self._track_max = max(getattr(self, "_track_max", 0.0), e)
        if e <= self.p["track_stop_rad"]:
            self._track_t0 = None
            return False
        if getattr(self, "_track_t0", None) is None:
            self._track_t0 = now
        if now - self._track_t0 >= self.p["track_stop_time"]:
            self._safe_stop(f"inseguimento: giunto {j + 1} a {math.degrees(e):.1f} deg dal comando da "
                            f"{now - self._track_t0:.1f} s (possibile urto o blocco)")
            return True
        return False

    def _safe_stop(self, reason):
        """Arresto di sicurezza: nessuna nuova pose, bersaglio del CLIK = posa attuale, rapporto scritto, stato SAFE_STOP.
        Su un robot reale questo NON sostituisce lo stop di protezione del controllore."""
        self.waypoints = []
        hold = getattr(self.io, "hold", None)
        if hold is not None:
            hold()
        else:
            cam = self.io.cam_pose()
            if cam is not None:
                self.io.send_target(cam)
        self.safety_event = reason
        self.io.log(f"ARRESTO DI SICUREZZA: {reason}")
        if self.current is not None:
            self.current.status = f"interrotto (sicurezza: {reason})"
        self._write_report()
        self._goto("SAFE_STOP")

    # ---------------- fase B: ricontrollo del percorso residuo e REPLAN ----------------
    _MOVE_STATES = ("SCAN_MOVE", "SWEEP_MOVE", "SWEEP_BACK", "STAGE_MOVE", "OBL_MOVE", "NEUTRAL_MOVE", "HOME")

    def _map_stamp(self):
        """Firma della mappa degli ostacoli: cambia quando arriva una nuvola nuova o si aggiunge una scatola."""
        cm = self._coll_model()
        return (getattr(self, "_cloud_ver", None), 0 if cm is None else len(cm.boxes), 0 if cm is None else len(cm.signs))

    def _remaining_path_hit(self):
        """Controlla la parte di percorso ancora da fare (dalla posizione attuale, attraverso la tappa in corso e le
        successive) contro la mappa ATTUALE. Soglia come in path_collides: il margine di collisione, ma mai sopra la
        distanza di adesso meno 2 mm (un braccio gia' vicino a un ostacolo puo' continuare se non peggiora).
        Restituisce None se libero, altrimenti (distanza [m], link critico, % del percorso residuo)."""
        cm, q = self._coll_model(), self.io.joint_pos()
        if cm is None or q is None or self.current_q is None:
            return None
        c0 = cm.min_clearance(q)
        thr = min(cm.margin, c0 - 0.002)
        chain = [np.asarray(self.current_q, float)] + [np.asarray(x, float) for x in self._wp_q]
        a, n_tot, k = np.asarray(q, float), len(chain), 0
        steps = int(self.p["recheck_steps"])
        for b in chain:
            k += 1
            for s_ in np.linspace(0, 1, steps + 1)[1:]:
                if cm.min_clearance((1 - s_) * a + s_ * b) < thr:
                    c, who = cm.min_clearance((1 - s_) * a + s_ * b, detail=True)
                    return c, who, 100.0 * (k - 1 + s_) / n_tot
            a = b
        return None

    def _predictive_check(self):
        """Con il braccio in movimento, quando la mappa e' cambiata, ricontrolla il percorso residuo. Se un ostacolo nuovo
        lo attraversa, ferma il braccio PRIMA che il monitor di sicurezza scatti (a safety_stop_margin) e passa a REPLAN."""
        if (not self.p.get("predictive_check", True) or self.state not in self._MOVE_STATES
                or self.current_q is None or self._coll_model() is None):
            return False
        now = self.io.now()
        if now - self._recheck_t < self.p["recheck_period_s"]:
            return False
        self._recheck_t = now + self._recheck_gap - self.p["recheck_period_s"]
        stamp = self._map_stamp()
        if stamp == self._map_seen:
            return False                      # mappa invariata dall'ultimo controllo pulito: il verdetto non cambia
        t0 = time.monotonic()
        hit = self._remaining_path_hit()
        dt = time.monotonic() - t0
        # il controllo blocca il nodo (e con lui monitor di sicurezza e comandi): se e' lungo, il prossimo e' piu' lontano
        self._recheck_gap = max(self.p["recheck_period_s"], self.p["recheck_duty"] * dt)
        self._recheck_t = self.io.now() + self._recheck_gap - self.p["recheck_period_s"]
        self._rc_n += 1
        self._rc_sum += dt
        self._rc_max = max(self._rc_max, dt)
        if dt > 2.0:                        # un solo messaggio se un controllo e' davvero lungo; le statistiche vanno nel rapporto
            self.io.log(f"Ricontrollo del percorso residuo: {dt:.2f} s di calcolo")
        if hit is None:
            self._map_seen = stamp
            return False
        c, who, pct = hit
        self.io.log(f"Ostacolo nuovo sul percorso residuo: {1000 * c:.0f} mm ({who}) al {pct:.0f}%: "
                    "fermo il braccio e ricalcolo")
        hold = getattr(self.io, "hold", None)
        if hold is not None:
            hold()
        else:
            cam = self.io.cam_pose()
            if cam is not None:
                self.io.send_target(cam)
        self.waypoints, self._wp_q, self.current_q = [], [], None
        self._replan_from = self.state
        self._goto("REPLAN")
        return True

    def _replan(self):
        """Nuova selezione dalla configurazione attuale con la mappa aggiornata (configurazioni, passaggi intermedi e,
        se serve, il pianificatore RRT). Dopo replan_max tentativi falliti il movimento e' abbandonato."""
        st, T = self._replan_from, self._goal_T
        m = self.current
        who = f"marker {m.marker_id}" if m is not None else st
        q_now = self.io.joint_pos()
        if self._last_q_target0 is not None and q_now is not None:     # la parte di giro non eseguita non conta
            self.wind -= self._last_q_target0 - float(q_now[0])
        self._replan_n += 1
        sel = None
        if T is not None and self._replan_n <= int(self.p["replan_max"]):
            sel = self._select(T, path=True, rmax=self._goal_rmax, via=True, rrt=bool(self.p["replan_use_rrt"]))
        if sel is not None and sel.status == "ok":
            via = "" if not sel.via else (f", con {len(sel.path)} passaggi" if len(sel.path) > 1 else "")
            self.io.log(f"REPLAN {self._replan_n} ({who}): nuovo percorso, ramo {sel.branch}, w = {sel.w:.3f}{via}")
            self.replans.append((who, st, "ok"))
            self._in_replan = True
            try:
                self._rmax_pending = self._goal_rmax
                self._send(T, q_target=sel.q, path=sel.path)
            finally:
                self._in_replan = False
            self._goto(st)
            return
        why = "tentativi esauriti" if sel is None else f"{sel.status}; {self._fmt_sel(sel)}"
        self.io.log(f"REPLAN ({who}): nessun percorso ({why})")
        self.replans.append((who, st, "fallito"))
        self._replan_n = 0
        if st == "STAGE_MOVE" and m is not None:
            final = self.stage_idx == len(self.stages) - 1
            if not final:
                self.io.log(f"Marker {m.marker_id}: tappa {self.stages[self.stage_idx]} m non raggiungibile, la salto")
                self._advance_stage()
            elif sel is not None and self._retry_after_neutral(m, sel):
                return
            else:
                self._finish_marker("non raggiunto (ostacolo nuovo sul percorso)")
        elif st == "OBL_MOVE":
            self._next_oblique()
        elif st == "SCAN_MOVE":
            self._next_scan()
        elif st == "SWEEP_MOVE":
            self._sweep_skipped += 1
            self._sweep_next()
        elif st == "SWEEP_BACK":
            self._next_scan()
        elif st == "NEUTRAL_MOVE":
            self._goto("NEXT_MARKER")
        else:                                  # HOME: il braccio resta dov'e'
            self.io.log("Ritorno a casa interrotto: il braccio resta nella posa attuale")
            self._write_report()
            self._goto("DONE")

    def _go_home(self):
        """Ritorno a casa con percorso nei giunti controllato; se non c'e' un percorso libero il braccio resta fermo."""
        self.current = None
        if not self._sel_enabled():
            self._send(self.home)
            self._goto("HOME")
            return
        # preferenza: la configurazione iniziale (riavvolge la base lungo lo stesso giro), se coincide con la posa
        # di casa (non e' cosi' quando casa = prima posa di scansione) e il percorso e' libero
        q0 = self._home_q()
        if q0 is not None:
            Tq = fk_cam(q0)
            if (np.linalg.norm(Tq[:3, 3] - self.home[:3, 3]) < 0.005
                    and math.degrees(rot_angle(Tq[:3, :3].T @ self.home[:3, :3])) < 2.0):
                self._send(self.home, q_target=q0)
                self._goto("HOME")
                return
        if self._send_checked(self.home, "Ritorno a casa"):
            self._goto("HOME")
            return
        self.io.log("Ritorno a casa non sicuro: il braccio resta nella posa attuale")
        self._write_report()
        self._goto("DONE")

    def _scan_az(self, T):
        return math.atan2(T[1, 3], T[0, 3])

    def _scan_candidates(self):
        """Pose di scansione ancora da fare, nell'ordine in cui provarle: prima le meno tentate, poi le piu' vicine in azimut alla
        camera (nei due versi: se una posa non e' raggiungibile andando avanti lo e' spesso girando dall'altra parte). A inizio
        scansione, e se la camera e' sull'asse della base, l'ordine e' quello della lista scan_angles_deg."""
        maxatt = int(self.p["scan_pose_max_attempts"])
        pend = [k for k in range(len(self.scan_targets))
                if k not in self._scan_visited and self._scan_attempts.get(k, 0) < maxatt]
        cam = self.io.cam_pose()
        if (self.p.get("scan_start_nearest", True) or not self._scan_visited or cam is None
                or math.hypot(cam[0, 3], cam[1, 3]) < 0.1):
            # con scan_start_nearest l'elenco e' gia' in ordine ciclico a partire dalla posa piu' vicina: si segue quell'ordine
            # (la scelta per vicinanza in azimut e' ambigua subito dopo la prima posa: +30 e -30 sono alla stessa distanza)
            return sorted(pend, key=lambda k: (self._scan_attempts.get(k, 0), k))
        a0 = self._scan_az(cam)
        def dist(k):
            d = (self._scan_az(self.scan_targets[k]) - a0 + math.pi) % (2 * math.pi) - math.pi
            return abs(d)
        return sorted(pend, key=lambda k: (self._scan_attempts.get(k, 0), dist(k)))

    def _send_scan(self):
        """Prossima posa di scansione: si prova la prima dell'elenco e, se non e' raggiungibile da dove si e', le successive
        (fino a scan_try_per_step per volta); quelle che falliscono restano da rifare e vengono ritentate piu' tardi, da
        un'altra posizione, fino a scan_pose_max_attempts tentativi. La ricerca dei passaggi in questa fase ha un tempo
        ridotto (scan_via_budget_s): ogni tentativo bloccava il nodo per 7-9 s."""
        tries = int(self.p["scan_try_per_step"])
        self._via_budget_override = float(self.p["scan_via_budget_s"])
        try:
            while True:
                cand = self._scan_candidates()
                if not cand:
                    break
                for k in cand[:tries]:
                    if self._send_checked(self.scan_targets[k], f"Posa di scansione {k}", allow_cartesian=True):
                        self.scan_idx = k
                        self._scan_visited.add(k)
                        if abs(self._last_roll_deg) > 1e-6:
                            self.io.log(f"Posa di scansione {k}: camera ruotata di {self._last_roll_deg:+.0f} deg attorno all'asse ottico")
                        self._goto("SCAN_MOVE")
                        return
                    self._scan_attempts[k] = self._scan_attempts.get(k, 0) + 1
                else:
                    continue            # nessuna delle prime da qui: i contatori sono cresciuti, si riprova con le altre
                break
        finally:
            self._via_budget_override = None
        left = [k for k in range(len(self.scan_targets)) if k not in self._scan_visited]
        if left:
            self.io.log(f"Pose di scansione non raggiunte: {left}")
        self._goto("PLAN")

    def _home_q(self):
        """Configurazione di partenza per il ritorno a casa, se il percorso in giunti e' libero (senza
        collisioni): il braccio riavvolge la base lungo lo stesso giro fatto in scansione."""
        q0 = getattr(self, "q_home", None)
        if q0 is None or not self._sel_enabled():
            return None
        cm = self._coll_model()
        if cm is not None and cm.path_collides(self.io.joint_pos(), q0, 24)[0]:
            return None
        return q0

    def _select(self, T, path=True, rmax=None, via=True, rrt=False):
        """Selezione per la posa T della camera partendo dai giunti attuali; None se non e' disponibile.
        via=False: niente passaggi intermedi (tappe facoltative e viste oblique: se non vanno si saltano).
        La ricerca dei passaggi ha un tempo massimo via_budget_s per tutta la selezione; il tempo impiegato, se
        supera 2 s, e' scritto nel log perche' il nodo e' bloccato mentre calcola."""
        self._use_via = via
        self._use_rrt = rrt
        self._via_deadline = time.monotonic() + float(self._via_budget_override if self._via_budget_override is not None
                                                      else self.p["via_budget_s"])
        self._rrt_deadline = time.monotonic() + float(self.p["rrt_budget_s"]) if rrt else None
        t0 = time.monotonic()
        sel = self._select_impl(T, path, rmax)
        dt = time.monotonic() - t0
        if dt > 2.0:
            self.io.log(f"Selezione della configurazione: {dt:.1f} s di calcolo")
        return sel

    def _select_impl(self, T, path=True, rmax=None):
        self._why = None
        if not self._sel_enabled():
            return None
        sel = select_config(T, self.io.joint_pos(), self._prm(path, rmax))
        self._why = sel
        fb = int(self.p["sel_roll_fallback_deg"])
        if rmax is None and sel.status != "ok" and fb > 0:
            # con la camera dritta la posa non e' fattibile: si prova il roll solo se serve (foto ruotata, segnalata nel log)
            for r in range(30, fb + 1, 30):          # il roll minimo che basta: 30, poi 60
                sel2 = select_config(T, self.io.joint_pos(), self._prm(path, r))
                if sel2.status == "ok":
                    sel2.note = self._fmt_sel(sel)       # perche' con roll 0 non andava
                    return sel2
        return sel

    def _feasible(self, T, path=False, rmax=None):
        """(ok, motivo). Con la selezione: esiste una configurazione valida. Senza: vecchio controllo
        sulla distanza dalla spalla (max_reach)."""
        sel = self._select(T, path, rmax)
        if sel is None:
            ok = self._reach(T) <= self.p["max_reach"]
            return ok, None if ok else "fuori portata"
        return sel.status == "ok", None if sel.status == "ok" else sel.status

    # ---------------- macchina a stati ----------------
    def tick(self):
        """Un ciclo della macchina a stati. Se dura piu' di 1 s (selezione della configurazione con molti candidati) il
        tempo del nodo, che con use_sim_time avanza solo quando il nodo elabora /clock, e' rimasto indietro: i timer
        impostati in questo ciclo (t_sent, t_state) risulterebbero scaduti al ciclo dopo ('posa non raggiunta' dopo 0.1 s).
        Si ripartono dal tempo aggiornato al ciclo successivo."""
        if self._resync:
            self._resync = False
            now = self.io.now()
            self.t_sent = now
            self.t_state = now
        t0 = time.monotonic()
        self._tick()
        dt = time.monotonic() - t0
        if dt > 0.5:
            # il nodo e' rimasto bloccato nel calcolo: in questo tempo i callback (/joint_states, comando) non sono stati
            # serviti, quindi la loro 'eta'' non e' un guasto. I controlli di freschezza ripartono da adesso.
            note = getattr(self.io, "note_blocked", None)
            if note is not None:
                note()
        if dt > 1.0:
            self._resync = True

    def _tick(self):
        self._refresh_cloud()
        if self._safety_check():
            return
        if self._predictive_check():
            return
        s = self.state
        if s == "INIT":
            cam = self.io.cam_pose()
            wait = []
            if cam is None:
                wait.append("TF base_link -> camera non disponibile")
            if not self.io.ready():
                wait.append("nessun clik_node in ascolto su /clik/target_pose")
            if self.io.now() - self.t_state < self.p["start_delay"]:
                wait.append(f"start_delay {self.p['start_delay']:.0f} s (tempo del nodo {self.io.now():.1f} s: se resta 0 non arriva /clock)")
            if wait:
                tm = time.monotonic()      # una riga ogni 5 s reali, cosi' un blocco in INIT non e' silenzioso
                if tm - getattr(self, "_init_log_t", 0.0) > 5.0:
                    self._init_log_t = tm
                    self.io.log("In attesa di partire: " + "; ".join(wait))
                return
            self.home = cam
            jp = getattr(self.io, "joint_pos", None)
            self.q_home = None if jp is None or jp() is None else np.array(jp(), float)
            self._build_scan()
            self.io.log(f"Posa iniziale della camera: {np.round(cam[:3, 3], 3)} "
                        f"({self._reach(cam):.3f} m dalla spalla); {len(self.scan_targets)} pose di scansione")
            if not self.scan_targets:
                self.io.log("Nessuna posa di scansione raggiungibile: ispezione annullata")
                self._write_report()
                self._goto("DONE")
                return
            # posa di ritorno a fine ispezione: quella iniziale, se il CLIK la puo' raggiungere;
            # altrimenti (es. braccio verticale, 0,998 m dalla spalla) la prima posa di scansione
            if self._feasible(cam, path=False)[0]:
                self.home = cam
                self.io.log("A fine ispezione il braccio tornera' nella posa iniziale")
            else:
                self.home = self.scan_targets[0]
                self.io.log(f"Posa iniziale non fattibile ({self._reach(cam):.3f} m dalla spalla): a fine ispezione "
                            "il braccio tornera' nella prima posa di scansione")
            self.scan_idx = 0
            self._scan_visited, self._scan_attempts = set(), {}
            self._send_scan()

        elif s == "SCAN_MOVE":
            if self._arrived():
                q = self.io.joint_pos()
                if q is not None and not any(abs(q[0] - v[0]) < math.radians(5) for v in self.q_scan):
                    self.q_scan.append(np.array(q, float))
                self._goto("SCAN_DWELL")
            elif self._motion_timed_out():
                self.io.log(f"Posa di scansione {self.scan_idx} non raggiunta, la salto")
                self._next_scan()

        elif s == "SCAN_DWELL":
            if self._timed_out(self.p["scan_dwell"]):
                for d in self._recent_any(self.t_state):
                    mid, T_bm = d[1], d[2]
                    rec = self.markers.setdefault(mid, MarkerRecord(mid))
                    rec.obs.append(T_bm)
                    rec.pool.append(self._pool_entry(d))
                self._start_sweep()

        elif s == "SWEEP_MOVE":
            if self._arrived():
                self._goto("SWEEP_DWELL")
            elif self._motion_timed_out():
                self.io.log(f"Basculamento a {self._sweep_cur:.0f} deg non raggiunto, lo salto")
                self._sweep_skipped += 1
                self._sweep_next()

        elif s == "SWEEP_BACK":
            if self._arrived() or self._motion_timed_out():
                self._next_scan()

        elif s == "SWEEP_DWELL":
            if self._timed_out(self.p["scan_sweep_dwell"]):
                # i marker visti SOLO a camera inclinata (es. un cartello sotto il piano del tavolo) non compaiono nelle soste
                # dritte: le loro rilevazioni del basculamento vanno nel ripiego di _merge_moving (usato solo per i marker con
                # meno di min_detections osservazioni in sosta, quindi non cambia quelli gia' mappati)
                if self.p.get("use_sweep_detections", True) and self.p["use_moving_detections"]:
                    for d in self._recent_any(self.t_state):
                        self.mov.setdefault(d[1], deque(maxlen=200)).append(d)
                self._sweep_done += 1
                self._sweep_next()

        elif s == "PLAN":
            self._plan()

        elif s == "NEXT_MARKER":
            self._next_marker()

        elif s == "STAGE_MOVE":
            if self._arrived():
                self._goto("STAGE_MEASURE")
            elif self._motion_timed_out():
                self._finish_marker("posa non raggiunta")

        elif s == "STAGE_MEASURE":
            self._stage_measure()

        elif s == "OBL_MOVE":
            if self._arrived():
                self._goto("OBL_MEASURE")
            elif self._motion_timed_out():
                self.io.log(f"Vista obliqua {self.obl_idx} non raggiunta, la salto")
                self._next_oblique()

        elif s == "OBL_MEASURE":
            self._oblique_measure()

        elif s == "REPLAN":
            self._replan()

        elif s == "SAFE_STOP":
            pass          # fermo: nessuna nuova pose; riavviare il nodo dopo aver controllato il robot

        elif s == "NEUTRAL_MOVE":
            if self._arrived() or self._motion_timed_out():
                self._goto("NEXT_MARKER")

        elif s == "HOME":
            if self._arrived() or self._motion_timed_out():
                self._write_report()
                self._goto("DONE")

    def _recent_any(self, since):
        return [d for d in self.dets if d[0] >= since]

    # ---------------- mappatura ----------------
    def _build_scan(self):
        """Pose di scansione: la camera mantiene l'orientamento iniziale, inclinato di scan_tilt_deg
        verso il basso, e viene portata a scan_radius dall'asse della base (nella direzione in cui
        guarda) e a quota scan_height; poi la posa viene ruotata attorno all'asse Z della base.
        Le pose oltre max_reach dalla spalla vengono scartate (il CLIK le rifiuterebbe)."""
        T0 = self.home.copy()
        # inclinazione: rotazione attorno a X del frame ottico; -tilt porta Z (vista) verso +Y (basso)
        T0[:3, :3] = T0[:3, :3] @ rot_x(-math.radians(self.p["scan_tilt_deg"]))
        p = T0[:3, 3].copy()
        if self.p["scan_radius"] > 0.0:
            # direzione orizzontale dell'asse ottico (la camera guarda verso l'esterno)
            v = T0[:2, 2].copy()
            if np.linalg.norm(v) < 1e-3:
                v = p[:2].copy()
            v /= np.linalg.norm(v)
            p[0], p[1] = self.p["scan_radius"] * v[0], self.p["scan_radius"] * v[1]
        if self.p["scan_height"] > 0.0:
            p[2] = self.p["scan_height"]
        T0[:3, 3] = p
        self.scan_targets = []
        kept = []
        for a in self.p["scan_angles_deg"]:
            T = make_T(rot_z(math.radians(a)), [0, 0, 0]) @ T0
            ok, why = self._feasible(T, path=False)
            if not ok:
                self.io.log(f"Posa di scansione a {a:.0f} deg scartata ({why}, {self._reach(T):.3f} m "
                            f"dalla spalla); riduci scan_radius/scan_height")
                continue
            self.scan_targets.append(T)
            kept.append(float(a))
        # ordine di visita: si parte dalla posa piu' vicina in azimut alla camera (di norma quella a 0 deg, cioe' dove il
        # braccio si trova gia') e si prosegue nell'ordine ciclico della lista: la rotazione resta monotona, senza il
        # salto iniziale verso scan_angles_deg[0] e senza ripassare dalla posizione di partenza
        if self.p.get("scan_start_nearest", True) and len(self.scan_targets) > 1:
            # la posa a 0 deg e' quella iniziale riportata a scan_radius/scan_height: e' la piu' vicina alla camera
            k0 = min(range(len(kept)), key=lambda k: abs((kept[k] + 180.0) % 360.0 - 180.0))
            if k0:
                self.scan_targets = self.scan_targets[k0:] + self.scan_targets[:k0]
                self.io.log(f"Scansione: si parte dalla posa piu' vicina alla camera (la {k0}-esima dell'elenco), "
                            "poi si prosegue nell'ordine ciclico")

    def _next_scan(self):
        self._send_scan()

    # ---------------- basculamento ai dwell di scansione ----------------
    def _start_sweep(self):
        """Dopo la sosta a una posa di scansione la camera si inclina ancora verso il basso (scan_tilt_sweep_deg) e resta
        ferma scan_sweep_dwell secondi, cosi' la mappa raccoglie anche gli ostacoli bassi e vicini alla base, fuori dal campo
        visivo della posa dritta. Le rilevazioni dei marker di questa sosta NON si usano: i marker si mappano solo dalla posa
        di scansione normale. Se una inclinazione non e' fattibile (collisioni, limiti, singolarita') si prova la successiva."""
        angs = sorted((float(a) for a in self.p.get("scan_tilt_sweep_deg", []) if float(a) > 1.0), reverse=True)
        if not angs or self.scan_idx >= len(self.scan_targets):
            self._next_scan()
            return
        self._sweep_T = self.scan_targets[self.scan_idx]
        self._sweep_queue = angs
        self._sweep_next()

    def _sweep_pose(self, deg):
        """La posa di scansione con la camera inclinata di altri 'deg' verso il basso, stessa posizione."""
        T = self._sweep_T.copy()
        T[:3, :3] = T[:3, :3] @ rot_x(-math.radians(deg))
        return T

    def _sweep_next(self):
        """Prossima inclinazione della lista; per ognuna, se non e' fattibile, si prova quella dopo (la lista e' in ordine
        decrescente: 45, 35, ...). Finita la lista si passa alla posa di scansione successiva."""
        while self._sweep_queue:
            a = self._sweep_queue.pop(0)
            if self._send_checked(self._sweep_pose(a), f"Basculamento {a:.0f} deg alla posa di scansione {self.scan_idx}"):
                self._sweep_cur = a
                self._goto("SWEEP_MOVE")
                return
            self._sweep_skipped += 1
        T = self._sweep_T
        self._sweep_T = None
        # prima di passare alla posa successiva la camera torna alla posa di scansione dritta: da li' il percorso verso la
        # prossima posa e' quello gia' usato senza basculamento (da una camera inclinata puo' essere singolare)
        if T is not None and self.p.get("scan_sweep_return", True) and self._send_checked(T, "Ritorno alla posa di scansione"):
            self._goto("SWEEP_BACK")
            return
        self._next_scan()

    # ---------------- classificazione e ordine di visita ----------------
    def _merge_moving(self):
        """Ripiego per i marker con poche osservazioni in sosta (meno di min_detections): si usano
        anche le rilevazioni fatte durante gli spostamenti di scansione. Un marker visto solo in
        movimento (es. molto lontano, al limite del rilevamento) entra cosi' in mappa e viene
        classificato. Quelle in sosta restano le sole usate quando bastano: sono le piu' precise.
        La posizione ottenuta e' approssimata, ma per la classificazione e la prima tappa basta:
        le tappe successive rimisurano da fermo."""
        if not self.p["use_moving_detections"]:
            return
        for mid, ds in sorted(self.mov.items()):
            rec = self.markers.get(mid)
            n_still = len(rec.obs) if rec is not None else 0
            if n_still >= self.p["min_detections"] or len(ds) < self.p["report_min_seen"]:
                continue
            if rec is None:
                rec = self.markers.setdefault(mid, MarkerRecord(mid))
            for d in ds:
                rec.obs.append(d[2])
                rec.pool.append(self._pool_entry(d))
            rec.obs_moving = len(ds)
            self.io.log(f"Marker {mid}: {n_still} osservazioni in sosta, aggiunte {len(ds)} "
                        "rilevazioni in movimento o nel basculamento")

    def _obs_position(self, m):
        """Posizione media delle osservazioni. Le rilevazioni fatte in movimento (in coda a m.obs) valgono
        in totale moving_total_weight osservazioni in sosta: sono sfasate rispetto alla TF e, se numerose,
        sposterebbero la media (marker 204: 30 in movimento contro 2 in sosta)."""
        P = np.array([T[:3, 3] for T in m.obs])
        k = m.obs_moving
        if k <= 0 or k >= len(P):
            return P.mean(axis=0)
        w = np.concatenate([np.ones(len(P) - k), np.full(k, self.p["moving_total_weight"] / k)])
        return (P * w[:, None]).sum(axis=0) / w.sum()

    def _plan(self):
        if self.p.get("scan_tilt_sweep_deg") and (self._sweep_done or self._sweep_skipped):
            self.io.log(f"Basculamento della camera in scansione: {self._sweep_done} inclinazioni eseguite, "
                        f"{self._sweep_skipped} saltate")
            self._sweep_done = self._sweep_skipped = 0
        self._merge_moving()
        d_final = self.p["approach_distances"][-1]
        reachable = []
        for m in self.markers.values():
            if len(m.obs) < self.p["min_detections"]:
                m.status = "scartato (poche rilevazioni)"
                continue
            m.est = make_T(self._orientation(m), self._obs_position(m))
        self._update_signs()
        for m in self.markers.values():
            if m.est is None or len(m.obs) < self.p["min_detections"]:
                continue
            T_photo = self._photo_pose(m.est, d_final)
            m.reach = self._reach(T_photo)
            ok, why = self._feasible(T_photo, path=False)
            if not ok:
                m.status = why          # fuori portata / quasi singolare / fuori limiti / ostacolo
                self.io.log(f"Marker {m.marker_id}: non fattibile in pianificazione ({why}); {self._fmt_sel(self._why)}")
            else:
                reachable.append(m)
        self.io.log("Mappatura conclusa: " + (", ".join(
            f"id {m.marker_id} ({len(m.obs)} oss.{f', di cui {m.obs_moving} in movimento' if m.obs_moving else ''}, "
            f"{m.status}, spalla {m.reach:.2f} m)"
            for m in sorted(self.markers.values(), key=lambda m: m.marker_id)) or "nessun marker"))
        unconf = self._unconfirmed()
        if unconf:
            self.io.log("Visti ma non confermati (mai rilevati in sosta): " + ", ".join(
                f"id {i} ({n} rilevazioni)" for i, n in unconf))
        # ordine: vicino piu' vicino, partendo dalla posizione attuale della camera
        cam = self.io.cam_pose()
        pos = cam[:3, 3] if cam is not None else self.home[:3, 3]
        self.queue = []
        order = self._order_q1(reachable, d_final) if self.p["order_by_q1"] else None
        if order is not None:
            self.queue = order
            reachable = []
        while reachable:
            nxt = min(reachable, key=lambda m: np.linalg.norm(
                self._photo_pose(m.est, d_final)[:3, 3] - pos))
            reachable.remove(nxt)
            self.queue.append(nxt)
            pos = self._photo_pose(nxt.est, d_final)[:3, 3]
        self.io.log("Ordine di visita: " + (", ".join(str(m.marker_id) for m in self.queue) or "-"))
        self._goto("NEXT_MARKER")

    def _order_q1(self, markers, d_final):
        """Ordine di visita che minimizza la rotazione totale della base (somma di |dq1|, piu' il ritorno
        a HOME) tenendo q1 entro +-q1_limit_deg. Il vecchio vicino-piu'-vicino in pianta ignora che q1 ha
        un limite fisico di +-360 gradi: visitando i marker in senso antiorario la base si avvolge e
        l'ultimo marker costringe a riavvolgerla di oltre 230 gradi. None se la simulazione non e' possibile."""
        import itertools
        jp = getattr(self.io, "joint_pos", None)
        cam = self.io.cam_pose()
        if jp is None or jp() is None or cam is None or not markers or len(markers) > 7:
            return None
        lim = math.radians(self.p["q1_limit_deg"])
        q1_0 = float(jp()[0])
        az = {m.marker_id: math.atan2(*(self._photo_pose(m.est, d_final)[:2, 3][::-1])) for m in markers}
        az0 = math.atan2(cam[1, 3], cam[0, 3])
        q_home = getattr(self, "q_home", None)
        q1_h = None if q_home is None else float(q_home[0])

        def step(q1, a_from, a_to):
            d = (a_to - a_from + math.pi) % (2 * math.pi) - math.pi
            cands = [q1 + d + k * 2 * math.pi for k in (-1, 0, 1)]
            cands = [c for c in cands if abs(c) <= lim]
            return min(cands, key=lambda c: abs(c - q1)) if cands else None

        best, best_cost = None, None
        for perm in itertools.permutations(markers):
            q1, a, cost, ok = q1_0, az0, 0.0, True
            for m in perm:
                n = step(q1, a, az[m.marker_id])
                if n is None:
                    ok = False
                    break
                cost += abs(n - q1)
                q1, a = n, az[m.marker_id]
            if not ok:
                continue
            if q1_h is not None:
                cost += abs(q1_h - q1)
            if best_cost is None or cost < best_cost:
                best, best_cost = perm, cost
        if best is None:
            return None
        self.io.log(f"Ordine per q1: rotazione totale della base stimata {math.degrees(best_cost):.0f} deg")
        return list(best)

    # ---------------- visita di un marker ----------------
    def _next_marker(self):
        if not self.queue:
            self._go_home()
            return
        self.current = self.queue.pop(0)
        cam = self.io.cam_pose()
        dist_now = np.linalg.norm(self.current.est[:3, 3] - cam[:3, 3])
        # tappe: solo quelle piu' vicine della distanza attuale; l'ultima (standoff) sempre
        self.stages = [d for d in self.p["approach_distances"][:-1] if d < dist_now - 0.05]
        self.stages.append(self.p["approach_distances"][-1])
        self.stage_idx = 0
        self.io.log(f"Marker {self.current.marker_id}: avvicinamento in {len(self.stages)} tappe "
                    f"{self.stages} (distanza attuale {dist_now:.2f} m)")
        self._send_stage()

    def _drift_retry(self, m, settle):
        """True se la camera si e' mossa oltre measure_drift_tol durante la finestra: la finestra riparte."""
        tol = self.p["measure_drift_tol"]
        cam1 = self.io.cam_pose()
        if tol <= 0 or self._meas_cam0 is None or cam1 is None:
            return False
        drift = float(np.linalg.norm(cam1[:3, 3] - self._meas_cam0[:3, 3]))
        if drift <= tol:
            return False
        n = int(self.p["measure_drift_retries"])
        if self._meas_retry < n:
            self._meas_retry += 1
            self.io.log(f"Marker {m.marker_id}: la camera si muove ancora durante la misura ({1000 * drift:.2f} mm), "
                        f"ripeto la finestra ({self._meas_retry}/{n})")
            self.t_state = self.io.now() - settle
            self._meas_cam0 = None
            return True
        self.io.log(f"Marker {m.marker_id}: deriva durante la misura {1000 * drift:.2f} mm (nessun altro tentativo)")
        return False

    def _stage_window(self):
        """Durata della finestra di misura: alla tappa finale (la foto) e' piu' lunga, per mediare piu' frame
        e ridurre il rumore sulla normale (0.3 m x 0.7 deg = 3.7 mm di errore laterale della camera)."""
        final = self.stage_idx == len(self.stages) - 1
        return max(self.p["measure_window"], self.p["final_measure_window"]) if final else self.p["measure_window"]

    def _stage_measure(self):
        m = self.current
        settle = self.p["settle_time"]
        win = self._stage_window()
        if getattr(self, "_meas_cam0", None) is None and self.io.now() - self.t_state >= settle:
            self._meas_cam0 = self.io.cam_pose()
        if self.io.now() - self.t_state < settle + win:
            return
        # deriva della camera durante la finestra: la misura e' la media della finestra, la foto e' dell'istante finale.
        # Se il braccio si muove ancora (oltre measure_drift_tol) la finestra si ripete
        if self._drift_retry(m, settle):
            return
        dets = self._recent(m.marker_id, self.t_state + settle)
        if len(dets) < self.p["min_frames"]:
            if self._timed_out(settle + 3 * win):
                final = self.stage_idx == len(self.stages) - 1
                if final:
                    cam = self.io.cam_pose()
                    d_est = float(np.linalg.norm(cam[:3, 3] - m.est[:3, 3])) if cam is not None and m.est is not None else float("nan")
                    n_all = len(self._recent(m.marker_id, self.t_state))
                    self.io.log(f"Marker {m.marker_id}: PERSO alla tappa finale: {n_all} rilevazioni dall'arrivo, "
                                f"{len(dets)} dopo l'assestamento (servono {self.p['min_frames']}), distanza camera-stima "
                                f"{d_est:.3f} m, correzioni fatte {m.corrections}, roll {self._last_roll_deg:+.0f} deg")
                    self._finish_marker("perso")
                else:                       # tappa intermedia: si prosegue con la stima precedente
                    self.io.log(f"Marker {m.marker_id} non visto alla tappa {self.stage_idx}, "
                                "proseguo con la stima precedente")
                    self._advance_stage()
            return

        n_st = sum(1 for d in dets if self._pool_entry(d)[2])
        if (self.stage_idx == len(self.stages) - 1 and n_st < self.p["min_stereo_frames"]
                and not self._timed_out(settle + 3 * win)):
            return            # alla tappa finale si aspetta qualche posa stereo in piu' (normale piu' precisa)

        # stima rinnovata in base_link: posizione dalla tappa attuale (la piu' vicina, quindi la
        # piu' precisa), orientamento dalla media di tutte le osservazioni accumulate
        dets = self._trim(dets)
        sdets = [d for d in dets if self._pool_entry(d)[2]]          # pose stereo vicine di QUESTA tappa
        self._diag_measure(m, dets, f"tappa {self.stage_idx + 1}/{len(self.stages)}")
        m.pool.extend(self._pool_entry(d) for d in dets)
        m.stereo_obs = sum(1 for e in m.pool if e[2])
        p_now = mean_pose([d[2] for d in dets])[:3, 3]
        # orientamento: se la tappa ha abbastanza pose stereo si usano SOLO quelle (la tappa attuale e'
        # la piu' vicina, quindi la piu' precisa); le tappe lontane avevano errori di 1-3 gradi
        closest = self.p["orient_closest_stage"] and len(sdets) >= self.p["min_stereo_frames"]
        R_est = mean_pose([d[2] for d in sdets])[:3, :3] if closest else self._orientation(m)
        m.est = make_T(R_est, p_now)
        m.refinements += 1
        final = self.stage_idx == len(self.stages) - 1
        if not final:
            self._advance_stage()
            return

        # ---- verifica alla tappa finale: errore nel frame camera ----
        T_cm = mean_pose([d[3] for d in (sdets if closest else dets)])
        d = self.stages[-1]
        err = T_cm[:3, 3] - np.array([0.0, 0.0, d])
        ang = math.degrees(math.acos(max(-1.0, min(1.0, -T_cm[2, 2]))))   # Z marker vs -Z camera
        m.pos_err_mm = 1000 * float(np.linalg.norm(err))
        m.lat_err_mm = 1000 * float(math.hypot(err[0], err[1]))
        m.dist_m = float(T_cm[2, 3])
        m.ang_err_deg = ang
        # l'angolo misurato in vista frontale non e' attendibile (6-8 gradi di errore): se la normale
        # viene dalle viste oblique, la verifica dell'angolo e' gia' fatta e qui conta la posizione
        oblique_ok = m.oblique_obs >= self.p["min_frames"] or m.stereo_obs >= self.p["min_frames"]
        if closest:       # normale stereo a 0,30 m: l'angolo misurato e' attendibile, tolleranza stretta
            ang_ok = ang <= self.p["verify_ang_tol_stereo_deg"]
            oblique_ok = True
        else:
            ang_ok = oblique_ok or ang <= self.p["verify_ang_tol_mono_deg"]
        ok = m.pos_err_mm <= 1000 * self.p["verify_pos_tol"] and ang_ok
        self.io.log(f"Marker {m.marker_id}: verifica errore {m.pos_err_mm:.1f} mm, {ang:.2f} deg"
                    f"{' (normale stereo, pose: ' + str(len(sdets)) + ')' if closest else (' (angolo frontale indicativo, normale dalle viste oblique/stereo)' if oblique_ok else '')}"
                    f" -> {'OK' if ok else 'da correggere'}")
        if ok:
            m.photo = self.io.save_photo(f"marker_{m.marker_id}", roll_deg=self._last_roll_deg)
            self._ground_truth(m)
            self._finish_marker("fotografato")
        elif m.corrections < self.p["max_corrections"]:
            # correzione: la posa voluta (dalla stima appena rinnovata) viene compensata con lo
            # scarto tra comando precedente e posa reale, cosi' si recupera anche un errore
            # sistematico del CLIK:  T_cmd' = T_des * T_reale^-1 * T_cmd
            m.corrections += 1
            T_des = self._photo_pose(m.est, d)
            cam = self.io.cam_pose()
            T_cmd = T_des @ inv_T(cam) @ self.target if cam is not None else T_des
            if self._send_checked(T_cmd, f"Marker {m.marker_id}: correzione {m.corrections}"):
                self._goto("STAGE_MOVE")
            else:
                self.io.log(f"Marker {m.marker_id}: correzione non sicura, foto nella posa attuale")
                m.photo = self.io.save_photo(f"marker_{m.marker_id}_fuori_tolleranza", roll_deg=self._last_roll_deg)
                self._ground_truth(m)
                self._finish_marker("fotografato (fuori tolleranza, correzione non sicura)")
        else:
            m.photo = self.io.save_photo(f"marker_{m.marker_id}_fuori_tolleranza", roll_deg=self._last_roll_deg)
            self._ground_truth(m)
            self._finish_marker("fotografato (fuori tolleranza)")

    def _trim(self, dets):
        """Scarta le rilevazioni con normale lontana piu' di meas_outlier_deg dalla mediana (tipicamente
        frame presi mentre il braccio non e' ancora fermo). Se ne restano meno di min_frames, le tiene tutte."""
        tol = self.p["meas_outlier_deg"]
        if tol <= 0 or len(dets) < 3:
            return dets
        N = np.array([np.asarray(d[2])[:3, 2] for d in dets])
        med = np.median(N, axis=0)
        med = med / np.linalg.norm(med)
        keep = [d for d, n in zip(dets, N)
                if math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(n, med)))))) <= tol]
        if len(keep) < self.p["min_frames"]:
            return dets
        if len(keep) < len(dets):
            self.io.log(f"Marker {dets[0][1]}: scartate {len(dets) - len(keep)} rilevazioni con normale "
                        f"a piu' di {tol:.1f} deg dalla mediana")
        return keep

    @staticmethod
    def _wrap_deg(x):
        return (x + 180.0) % 360.0 - 180.0

    @staticmethod
    def _tilt_deg(v):
        """Imbardata e beccheggio [deg] di un vettore nel frame base (x,y orizzontali, z verticale)."""
        return math.degrees(math.atan2(v[1], v[0])), math.degrees(math.asin(max(-1.0, min(1.0, float(v[2])))))

    def _diag_measure(self, m, dets, fase):
        """Una riga di diagnosi per misura: errori CON SEGNO della normale stimata (frame base e frame
        camera), posizione del marker nel frame camera e orientamento della camera, rispetto al GT.
        Serve a capire se il bias e' costante (estrinseci/TF) o dipende dalla distanza (disparita')."""
        g = self._gt_marker(m.marker_id)
        cam = self.io.cam_pose()
        if g is None or cam is None or not dets:
            return
        c, n = g
        Rc = cam[:3, :3]
        gy, gp = self._tilt_deg(n)
        yaw, pit, exs, eys = [], [], [], []
        n_cam_gt = Rc.T @ n
        gx = math.degrees(math.atan2(n_cam_gt[0], -n_cam_gt[2]))
        gyc = math.degrees(math.atan2(n_cam_gt[1], -n_cam_gt[2]))
        for d in dets:
            y_, p_ = self._tilt_deg(np.asarray(d[2])[:3, 2])
            yaw.append(self._wrap_deg(y_ - gy)); pit.append(p_ - gp)
            v = np.asarray(d[3])[:3, 2]
            exs.append(math.degrees(math.atan2(v[0], -v[2])) - gx)
            eys.append(math.degrees(math.atan2(v[1], -v[2])) - gyc)
        pc_gt = Rc.T @ (c - cam[:3, 3])
        pc = np.mean([np.asarray(d[3])[:3, 3] for d in dets], axis=0)
        a_y, a_p = self._tilt_deg(cam[:3, 2])
        ty, tp = self._tilt_deg(-n)
        self.diag.append({
            "id": m.marker_id, "fase": fase, "n_rilevazioni": len(dets),
            "n_stereo_vicine": sum(1 for d in dets if self._pool_entry(d)[2]),
            "distanza_camera_marker_m": round(float(np.linalg.norm(pc)), 4),
            "normale_imbardata_deg": round(float(np.mean(yaw)), 3), "normale_imbardata_std": round(float(np.std(yaw)), 3),
            "normale_beccheggio_deg": round(float(np.mean(pit)), 3), "normale_beccheggio_std": round(float(np.std(pit)), 3),
            "normale_err_cam_x_deg": round(float(np.mean(exs)), 3), "normale_err_cam_y_deg": round(float(np.mean(eys)), 3),
            "pos_err_cam_x_mm": round(1000 * float(pc[0] - pc_gt[0]), 2),
            "pos_err_cam_y_mm": round(1000 * float(pc[1] - pc_gt[1]), 2),
            "pos_err_cam_z_mm": round(1000 * float(pc[2] - pc_gt[2]), 2),
            "asse_camera_imbardata_deg": round(self._wrap_deg(a_y - ty), 3),
            "asse_camera_beccheggio_deg": round(a_p - tp, 3),
            "cam_x_m": round(float(cam[0, 3]), 4), "cam_y_m": round(float(cam[1, 3]), 4),
            "cam_z_m": round(float(cam[2, 3]), 4)})

    def _gt_entries(self):
        """[(id, x, y, yaw, offset del centro nel frame del modello)] da gt_markers.
        gt_stride 4: [id, x, y, yaw, ...] con la quota di gt_marker_offset[2] uguale per tutti;
        gt_stride 5: [id, x, y, yaw, z_centro, ...] con la quota del centro del marker per ogni marker."""
        gt = list(self.p["gt_markers"])
        st = int(self.p.get("gt_stride", 4))
        off = list(self.p["gt_marker_offset"])
        out = []
        for i in range(0, len(gt) - st + 1, st):
            out.append((int(gt[i]), gt[i + 1], gt[i + 2], gt[i + 3],
                        np.array([off[0], off[1], gt[i + 4] if st >= 5 else off[2]])))
        return out

    def _gt_marker(self, marker_id):
        """Centro c e normale n veri del marker (da gt_markers), oppure None."""
        for gid, x, y, yaw, offv in self._gt_entries():
            if gid == marker_id:
                R = rot_z(yaw)
                c = np.array([x, y, 0.0]) + R @ offv
                return c, R @ np.array([-1.0, 0.0, 0.0])
        return None

    def _ground_truth(self, m):
        """Errore vero della posa di foto, se la posa del marker e' nota (gt_markers: id, x, y, yaw
        del modello nel mondo, come nel file .sdf; base_link coincide con l'origine del mondo)."""
        for gid, x, y, yaw, offv in self._gt_entries():
            if gid != m.marker_id:
                continue
            R = rot_z(yaw)
            c = np.array([x, y, 0.0]) + R @ offv   # centro marker
            n = R @ np.array([-1.0, 0.0, 0.0])          # normale uscente dalla faccia (-X modello)
            cam = self.io.cam_pose()
            if cam is None:
                return
            d = self.p["approach_distances"][-1]
            v = cam[:3, 3] - c
            along = float(np.dot(v, n))
            lat = v - along * n
            ay, ap = self._tilt_deg(cam[:3, 2])
            ty, tp = self._tilt_deg(-n)
            ey, ep = self._tilt_deg(m.est[:3, 2]) if m.est is not None else (float("nan"),) * 2
            ny_, np_ = self._tilt_deg(n)
            m.gt.update({
                "gt_asse_imbardata_deg": round(self._wrap_deg(ay - ty), 3),
                "gt_asse_beccheggio_deg": round(ap - tp, 3),
                "gt_normale_imbardata_deg": round(self._wrap_deg(ey - ny_), 3),
                "gt_normale_beccheggio_deg": round(ep - np_, 3),
                "gt_errore_pos_mm": round(1000 * float(np.linalg.norm(cam[:3, 3] - (c + d * n))), 2),
                "gt_distanza_m": round(along, 4),
                "gt_laterale_mm": round(1000 * float(np.linalg.norm(lat)), 2),
                "gt_angolo_deg": round(math.degrees(math.acos(
                    max(-1.0, min(1.0, float(np.dot(cam[:3, 2], -n)))))), 3)})
            self.io.log(f"Marker {m.marker_id} ground truth: errore {m.gt['gt_errore_pos_mm']:.1f} mm "
                        f"(laterale {m.gt['gt_laterale_mm']:.1f} mm, distanza {m.gt['gt_distanza_m']:.3f} m), "
                        f"angolo {m.gt['gt_angolo_deg']:.2f} deg")
            return

    def _advance_stage(self):
        self.stage_idx += 1
        self._send_stage()

    def _send_stage(self):
        """Invia la tappa corrente; prima della tappa finale esegue le viste oblique."""
        m = self.current
        final = self.stage_idx == len(self.stages) - 1
        if final and not m.oblique_done and len(self.p["oblique_angles_deg"]) > 0 \
                and self.p["skip_oblique_if_stereo"] and m.stereo_obs >= self.p["min_frames"]:
            # pose stereo vicine sufficienti: la normale e' gia' affidabile, viste oblique saltate
            m.oblique_done = True
            self.io.log(f"Marker {m.marker_id}: normale da {m.stereo_obs} pose stereo, viste oblique saltate")
        if final and not m.oblique_done and len(self.p["oblique_angles_deg"]) > 0:
            m.oblique_done = True
            self.obl_targets = []
            for a in self.p["oblique_angles_deg"]:
                T = self._oblique_pose(m.est, math.radians(a), self.p["oblique_distance"])
                ok, why = self._feasible(T, path=False, rmax=int(self.p["sel_roll_max_deg"]))
                if ok:
                    self.obl_targets.append((a, T))
                else:
                    self.io.log(f"Marker {m.marker_id}: vista obliqua a {a:+.0f} deg non fattibile "
                                f"({why}), la salto; {self._fmt_sel(self._why)}")
            if self.obl_targets:
                self.obl_idx = -1
                self._next_oblique()
                return
        T = self._photo_pose(m.est, self.stages[self.stage_idx])
        sel = self._select(T, path=True, via=final)
        if sel is not None and sel.status != "ok":
            if final:
                self.io.log(f"Marker {m.marker_id}: posa di foto non fattibile ({sel.status}); {self._fmt_sel(sel)}")
                if self._retry_after_neutral(m, sel):
                    return
                self._finish_marker(f"non fotografabile ({sel.status})")
                return
            self.io.log(f"Marker {m.marker_id}: tappa {self.stages[self.stage_idx]} m non fattibile "
                        f"({sel.status}), la salto; {self._fmt_sel(sel)}")
            self._advance_stage()
            return
        if sel is not None:
            self.io.log(f"Marker {m.marker_id}: tappa {self.stages[self.stage_idx]} m, ramo {sel.branch}, "
                        f"w = {sel.w:.3f}, roll {math.degrees(sel.roll):+.0f}"
                        f"{' (camera ruotata: con roll 0 non fattibile: ' + sel.note + ')' if abs(sel.roll) > 1e-6 else ''}")
            self._note_sel(f"Marker {m.marker_id}: tappa {self.stages[self.stage_idx]} m", sel)
        self._send(T, q_target=None if sel is None else sel.q, path=None if sel is None else sel.path)
        self._goto("STAGE_MOVE")

    def _retry_after_neutral(self, m, sel):
        """Foto rifiutata per il PERCORSO (collisione o singolarita'), non per la posa: il braccio parte da una
        configurazione scomoda, che dipende dall'ordine di visita. Una volta sola rientra in una posa neutra
        dell'anello di scansione (la piu' vicina in azimut al marker) e ritenta il marker."""
        if (not self.p.get("retry_after_neutral", True) or m.retried or not self.scan_targets
                or sel.status not in ("ostacolo", "percorso singolare")):
            return False
        m.retried = True
        az = math.atan2(m.est[1, 3], m.est[0, 3])
        T = min(self.scan_targets, key=lambda Ts: abs((math.atan2(Ts[1, 3], Ts[0, 3]) - az + math.pi) % (2 * math.pi) - math.pi))
        if not self._send_checked(T, f"Marker {m.marker_id}: rientro neutro prima di ritentare"):
            return False
        self.io.log(f"Marker {m.marker_id}: ritento dopo un rientro nella posa neutra dell'anello di scansione")
        m.status = "rimandato"
        self.queue.insert(0, m)
        self.current = None
        self._goto("NEUTRAL_MOVE")
        return True

    def _oblique_pose(self, T_base_M, angle, d):
        """Posa a distanza d dal marker, ruotata di angle attorno alla verticale (Z della base)
        passante per il centro del marker: la camera continua a guardare il centro, ma con un
        angolo di vista pari ad angle."""
        c = T_base_M[:3, 3]
        Rz = make_T(rot_z(angle), [0, 0, 0])
        return make_T(np.eye(3), c) @ Rz @ make_T(np.eye(3), -c) @ self._photo_pose(T_base_M, d)

    def _oblique_measure(self):
        m = self.current
        settle = self.p["settle_time"]
        if getattr(self, "_meas_cam0", None) is None and self.io.now() - self.t_state >= settle:
            self._meas_cam0 = self.io.cam_pose()
        if self.io.now() - self.t_state < settle + self.p["measure_window"]:
            return
        # deriva della camera durante la finestra: la misura e' la media della finestra, la foto e' dell'istante finale.
        # Se il braccio si muove ancora (oltre measure_drift_tol) la finestra si ripete
        if self._drift_retry(m, settle):
            return
        dets = self._recent(m.marker_id, self.t_state + settle)
        if len(dets) < self.p["min_frames"] and not self._timed_out(settle + 3 * self.p["measure_window"]):
            return
        if dets:
            views = [self._view_angle(d[3]) for d in dets]
            self._diag_measure(m, dets, f"obliqua {self.obl_targets[self.obl_idx][0]:+.0f}")
            m.pool.extend(self._pool_entry(d) for d in dets)
            m.oblique_obs += len(dets)
            self.io.log(f"Marker {m.marker_id}: vista obliqua {self.obl_targets[self.obl_idx][0]:+.0f} deg, "
                        f"{len(dets)} frame, angolo di vista misurato {np.mean(views):.1f} deg")
        else:
            self.io.log(f"Marker {m.marker_id}: nessuna rilevazione nella vista obliqua {self.obl_idx}")
        self._next_oblique()

    def _next_oblique(self):
        m = self.current
        while True:
            self.obl_idx += 1
            if self.obl_idx >= len(self.obl_targets):
                break
            a, T = self.obl_targets[self.obl_idx][:2]
            # come per le tappe: configurazione scelta da select_config (limiti, collisioni, percorso in giunti)
            # e percorso lineare nei giunti; senza, il CLIK sceglie da solo il verso e puo' fare mezzo giro
            sel = self._select(T, path=True, rmax=int(self.p["sel_roll_max_deg"]), via=False)
            if sel is not None and sel.status != "ok":
                self.io.log(f"Marker {m.marker_id}: vista obliqua a {a:+.0f} deg non raggiungibile da qui "
                            f"({sel.status}), la salto; {self._fmt_sel(sel)}")
                continue
            if sel is not None:
                q_now = self.io.joint_pos()
                self.io.log(f"Marker {m.marker_id}: obliqua {a:+.0f} deg, ramo {sel.branch}, roll {math.degrees(sel.roll):+.0f}, "
                            f"w = {sel.w:.3f}, q1 {math.degrees(q_now[0]):+.0f} -> {math.degrees(sel.q[0]):+.0f} deg "
                            f"(dq1 {math.degrees(sel.q[0] - q_now[0]):+.0f})")
            self._rmax_pending = int(self.p["sel_roll_max_deg"])      # il REPLAN rifa' la selezione con lo stesso roll massimo
            self._send(T, q_target=None if sel is None else sel.q, path=None if sel is None else sel.path)
            self._goto("OBL_MOVE")
            return
        old = m.est[:3, 2].copy()
        m.est = make_T(self._orientation(m), m.est[:3, 3])
        dn = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(old, m.est[:3, 2]))))))
        self.io.log(f"Marker {m.marker_id}: normale aggiornata dalle viste oblique ({dn:.2f} deg di correzione)")
        self._send_stage()

    def _view_angle(self, T_cm):
        """Angolo tra asse ottico e normale del marker (0 = vista frontale) [deg]."""
        return math.degrees(math.acos(max(-1.0, min(1.0, -float(T_cm[2, 2])))))

    def _pool_entry(self, d):
        """(T_base_M, angolo di vista, affidabile da stereo) per una rilevazione d."""
        dist = float(np.linalg.norm(d[3][:3, 3]))
        stereo = len(d) > 4 and d[4] and dist <= self.p["stereo_max_dist"]
        return (d[2], self._view_angle(d[3]), stereo)

    def _orientation(self, m):
        """Orientamento del marker: media delle sole osservazioni oblique (angolo di vista
        >= min_view_angle_deg); se sono meno di min_frames, media di tutte."""
        # pose stereo vicine: affidabili a qualunque angolo di vista; se bastano, si usano solo
        # quelle (piu' precise delle oblique mono); altrimenti le viste oblique, poi tutte
        sel = [T for T, a, st in m.pool if st]
        if len(sel) < self.p["min_frames"]:
            sel = [T for T, a, st in m.pool if a >= self.p["min_view_angle_deg"]]
        if len(sel) < self.p["min_frames"]:
            sel = [T for T, _, _ in m.pool] or [m.est]
        return mean_pose(sel)[:3, :3]

    def _finish_marker(self, status):
        self.current.roll_deg = self._last_roll_deg
        self.current.status = status
        self.io.log(f"Marker {self.current.marker_id}: {status}")
        self._goto("NEXT_MARKER")

    # ---------------- rapporto ----------------
    def _unconfirmed(self):
        """[(id, n rilevazioni)] dei marker visti almeno report_min_seen volte ma mai in mappa."""
        return [(i, int(r[0])) for i, r in sorted(self.seen.items())
                if i not in self.markers and r[0] >= self.p["report_min_seen"]]

    def _write_report(self):
        te = getattr(self, "_track_max", None)
        if te is not None:
            self.io.log(f"Sicurezza: scarto massimo comando-reale dei giunti {math.degrees(te):.2f} deg "
                        f"(soglia {math.degrees(self.p['track_stop_rad']):.1f} deg per {self.p['track_stop_time']:.1f} s)")
        if self._rc_n:
            self.io.log(f"Ricontrollo del percorso residuo: {self._rc_n} controlli, {1000 * self._rc_sum / self._rc_n:.0f} ms in media, "
                        f"{1000 * self._rc_max:.0f} ms al massimo")
        if self.replans:
            self.io.log("REPLAN eseguiti: " + "; ".join(f"{w} ({s}): {e}" for w, s, e in self.replans))
        c = getattr(self, "_c_min_run", None)
        if c is not None:
            self.io.log(f"Sicurezza: distanza minima misurata dai giunti reali durante l'ispezione {1000 * c:.1f} mm"
                        f"{'; ARRESTO: ' + self.safety_event if getattr(self, 'safety_event', None) else ''}")
        rows = []
        for m in sorted(self.markers.values(), key=lambda m: m.marker_id):
            if m.est is not None:
                px, py, pz = (round(float(v), 4) for v in m.est[:3, 3])
                nx, ny, nz = (round(float(v), 4) for v in m.est[:3, 2])
                g = self._gt_marker(m.marker_id)
                if g is not None:     # errore della stima del marker, per tutti (anche fuori portata)
                    m.gt["gt_errore_marker_mm"] = round(1000 * float(np.linalg.norm(m.est[:3, 3] - g[0])), 2)
                    m.gt["gt_errore_normale_deg"] = round(math.degrees(math.acos(
                        max(-1.0, min(1.0, float(np.dot(m.est[:3, 2], g[1])))))), 3)
            else:
                px = py = pz = nx = ny = nz = float("nan")
            rows.append({
                "id": m.marker_id, "esito": m.status,
                "x_m": px, "y_m": py, "z_m": pz,           # centro del marker stimato, base_link
                "nx": nx, "ny": ny, "nz": nz,             # normale stimata (uscente dalla faccia)
                "osservazioni": len(m.obs),
                "osservazioni_movimento": m.obs_moving,
                "rilevazioni_totali": int(self.seen.get(m.marker_id, [len(m.obs)])[0]),
                "distanza_spalla_m": round(m.reach, 3),
                "distanza_finale_m": round(m.dist_m, 4),
                "errore_pos_mm": round(m.pos_err_mm, 2),
                "errore_laterale_mm": round(m.lat_err_mm, 2),
                "errore_angolo_deg": round(m.ang_err_deg, 3),
                "raffinamenti": m.refinements, "correzioni": m.corrections,
                "frame_obliqui": m.oblique_obs,
                "pose_stereo": m.stereo_obs,
                "roll_deg": round(m.roll_deg, 1),
                **{k: m.gt.get(k, float("nan")) for k in
                   ("gt_errore_marker_mm", "gt_errore_normale_deg", "gt_errore_pos_mm", "gt_distanza_m",
                    "gt_laterale_mm", "gt_angolo_deg", "gt_normale_imbardata_deg",
                    "gt_normale_beccheggio_deg", "gt_asse_imbardata_deg", "gt_asse_beccheggio_deg")},
                "foto": m.photo})
        # marker visti ma mai confermati in sosta: riga con la sola posizione media APPROSSIMATA
        # (rilevazioni anche in movimento, non filtrate), nessuna stima di normale ne' di portata
        nan = float("nan")
        for i, n in self._unconfirmed():
            c = self.seen[i][1] / self.seen[i][0]
            rows.append({
                "id": i, "esito": "visto, non confermato",
                "x_m": round(float(c[0]), 4), "y_m": round(float(c[1]), 4), "z_m": round(float(c[2]), 4),
                "nx": nan, "ny": nan, "nz": nan,
                "osservazioni": 0, "osservazioni_movimento": 0, "rilevazioni_totali": n,
                "distanza_spalla_m": nan, "distanza_finale_m": nan,
                "errore_pos_mm": nan, "errore_laterale_mm": nan, "errore_angolo_deg": nan,
                "raffinamenti": 0, "correzioni": 0, "frame_obliqui": 0, "pose_stereo": 0, "roll_deg": nan,
                **{k: nan for k in ("gt_errore_marker_mm", "gt_errore_normale_deg", "gt_errore_pos_mm",
                                    "gt_distanza_m", "gt_laterale_mm", "gt_angolo_deg",
                                    "gt_normale_imbardata_deg", "gt_normale_beccheggio_deg",
                                    "gt_asse_imbardata_deg", "gt_asse_beccheggio_deg")},
                "foto": ""})
        self.report_rows = rows
        self.io.write_report(rows)
        if self.diag and hasattr(self.io, "write_csv"):
            self.io.write_csv("diagnosi_normale.csv", self.diag)
        self.io.log("RAPPORTO: " + "; ".join(f"id {r['id']} {r['esito']}" for r in rows) if rows
                    else "RAPPORTO: nessun marker trovato")


# ===================================================================================
# Nodo ROS 2
# ===================================================================================

DEFAULTS = {
    "base_frame": "base_link",
    "camera_frame": "zed_left_camera_frame_optical",   # frame controllato dal CLIK (tip_link)
    "markers_topic": "/aruco/markers",
    "image_topic": "/zed/left/image",
    "target_topic": "/clik/target_pose",
    "standoff_quat": [0.7071068, 0.7071068, 0.0, 0.0],   # orientamento camera nel frame marker
    "approach_distances": [0.55, 0.30],                    # tappe; l'ultima e' la distanza della foto
    "oblique_angles_deg": [-30.0, 30.0],                   # viste oblique prima della foto ([] = nessuna)
    "oblique_distance": 0.45,
    "skip_oblique_if_stereo": True,                       # salta le viste oblique se ci sono pose stereo
    "stereo_max_dist": 0.6,                               # [m] pose stereo oltre: non usate per la normale
    "min_view_angle_deg": 15.0,                            # sotto: l'osservazione non stima la normale
    "scan_angles_deg": [-120.0, -60.0, 0.0, 60.0, 120.0, 180.0],   # in ordine: rotazione monotona
    "scan_start_nearest": True,                            # parte dalla posa piu' vicina alla camera e prosegue SEMPRE nello stesso verso, in ordine ciclico (niente salto iniziale ne' scansioni a ritroso); False = elenco come scritto, poi vicinanza in azimut
    "scan_radius": 0.45,                                   # [m] 0 = raggio della posa iniziale
    "scan_height": 0.75,                                   # [m] 0 = quota della posa iniziale
    "scan_tilt_deg": 5.0,
    "scan_dwell": 1.5,
    "scan_try_per_step": 3,                                # pose provate di fila prima di rimandare le altre (poi si riprova con quelle rimaste)
    "scan_pose_max_attempts": 2,                           # tentativi di invio per ogni posa di scansione, prima di rinunciarci
    "scan_via_budget_s": 2.0,                              # [s reali] tempo massimo della ricerca dei passaggi per una posa di scansione
    "scan_tilt_sweep_deg": [45.0],                         # inclinazioni AGGIUNTIVE verso il basso a ogni sosta di scansione, per gli ostacoli bassi ([] = nessuna)
    "scan_sweep_return": True,                             # dopo il basculamento la camera torna alla posa di scansione dritta prima della successiva
    "scan_sweep_dwell": 2.5,                               # [s] sosta a ogni inclinazione (la mappa conferma un voxel dopo confirm_hits nuvole)
    "min_detections": 3,
    "use_sweep_detections": True,                          # ripiego: anche le rilevazioni del basculamento, per i marker visti solo a camera inclinata
    "use_moving_detections": True,                         # ripiego: rilevazioni in SCAN_MOVE se quelle in sosta sono < min_detections
    "moving_total_weight": 1.0,                            # peso complessivo (in osservazioni in sosta) delle rilevazioni in movimento nella media
    "report_min_seen": 2,                                  # rilevazioni (anche in movimento) per citare nel rapporto un marker mai confermato
    "shoulder_height": 0.1625,
    "max_reach": 0.95,                                    # usato solo se use_ik_selection e' false
    "use_ik_selection": True,                              # fattibilita' e ramo scelti con ur5e_select
    "sel_w_min": 0.03,                                     # manipolabilita' minima (soglia del DLS)
    "sel_z_min": 0.0,                                      # gomito, polso, camera sopra questo piano [m]
    "sel_alpha": 1.0,                                      # peso manovrabilita'
    "sel_beta": 0.05,                                      # peso spostamento nei giunti [1/rad^2]
    "sel_w_ref": 0.08,                                     # manipolabilita' di riferimento
    "sel_limit_margin_deg": 10.0,                          # margine dai limiti dei giunti (+-360)
    "sel_roll_max_deg": 30.0,                              # roll massimo provato attorno all'asse ottico (>=180: tutti)
    "sel_roll_search": False,                              # True = prova anche altri roll della camera
    "use_collision": True,                                 # controllo di collisione camera/polso/avambraccio/suolo/cartelli
    "collision_margin": 0.02,                              # distanza minima dalle superfici [m] (posa e percorso)
    "collision_ground_z": 0.0,                             # quota del suolo in base_link [m]: 0 = piano della base; robot su un tavolo alto 0.73 m: -0.73 (con sel_z_min e il tavolo in obstacle_boxes)
    "path_check_steps": 24,                                # campioni del controllo di collisione lungo ogni percorso nei giunti
    "sel_roll_stage_max_deg": 0.0,                         # roll ammesso per scansione, tappe, foto, correzioni, ritorno (0 = camera dritta)
    "sel_roll_fallback_deg": 60.0,                         # se con roll 0 la posa non e' fattibile: roll massimo provato (0 = mai)
    "sel_w_min_upright": 0.025,                            # w minima per le pose con camera dritta (roll 0); le pose ruotate e le oblique usano sel_w_min
    "measure_drift_tol": 0.0005,                           # [m] movimento max della camera durante la finestra di misura (0 = controllo spento)
    "measure_drift_retries": 2,                            # ripetizioni della finestra se si muove
    "obstacle_boxes": [-1.0],                              # ostacoli statici: [x,y,z,sx,sy,sz,yaw_deg, ...] in base_link ([-1] = nessuno)
    "use_pointcloud": False,                               # nuvola di punti (obstacle_map_node) come ostacolo, in pose, percorsi e monitor
    "cloud_map_topic": "/obstacles/points",                # mappa degli ostacoli in base_link
    "cloud_voxel": 0.03,                                   # [m] lato dei voxel della mappa (uguale a voxel di obstacle_map_node)
    "cloud_required": False,                               # true = senza mappa aggiornata da cloud_max_age_s arresto di sicurezza
    "cloud_max_age_s": 3.0,                                # [s, tempo reale] eta' massima dell'ultima mappa
    "safety_monitor": True,                                # monitor a runtime: distanza dai giunti reali, arresto di sicurezza
    "safety_stop_margin": 0.010,                           # [m] sotto questa distanza (dai giunti reali) il braccio si ferma
    "safety_lookahead_s": 0.1,                             # [s] la stessa soglia vale per la posa prevista a velocita' costante
    "track_monitor": True,                                 # arresto se il braccio non segue il comando (urto o blocco)
    "track_cmd_topic": "/forward_position_controller/commands",   # uscita del CLIK: comando di posizione dei giunti
    "track_stop_rad": 0.05,                                # [rad] scarto comando-reale oltre il quale si conta il tempo
    "track_stop_time": 0.3,                                # [s] durata dello scarto per scattare
    "joint_timeout": 2.0,                                  # [s, tempo reale] /joint_states piu' vecchio di cosi': arresto
    "sel_path_step_deg": 15.0,                             # passo delle pose intermedie nei giunti
    "use_via": True,                                       # percorso diretto bloccato: prova un passaggio intermedio (configurazione iniziale e di scansione)
    "via_max_candidates": 3,                               # candidati (i migliori) per cui si provano i passaggi
    "via_max_tries": 4,                                    # passaggi provati per candidato (i piu' vicini nei giunti)
    "predictive_check": True,                              # fase B: ricontrolla il percorso residuo quando la mappa cambia
    "recheck_duty": 4.0,                                   # il prossimo ricontrollo dopo almeno recheck_duty x la durata dell'ultimo (il nodo resta libero >= 80% del tempo)
    "recheck_period_s": 1.0,                               # [s] intervallo minimo tra due ricontrolli
    "recheck_steps": 3,                                    # campioni di collisione per ogni tratto del percorso residuo
    "replan_max": 2,                                       # REPLAN per movimento prima di abbandonarlo
    "replan_use_rrt": True,                                # nel REPLAN, se i passaggi non bastano: pianificatore RRT-Connect
    "rrt_budget_s": 6.0,                                   # [s reali] tempo massimo del pianificatore in una selezione
    "rrt_max_candidates": 2,                               # candidati per cui si prova il pianificatore
    "rrt_step_deg": 12.0,                                  # passo massimo dell'albero [gradi nei giunti]
    "via_budget_s": 6.0,                                   # [s reali] tempo massimo per la ricerca dei passaggi in una selezione
    "retry_after_neutral": True,                           # foto rifiutata per il percorso: una volta, rientro neutro e nuovo tentativo
    "sign_height_from_marker": True,                       # quota di palo e cartello nel modello = quota del marker stimato (False: 0.75)
    "photo_derotate": True,                                # foto con camera ruotata: salva anche l'immagine raddrizzata (la originale resta _originale)
    "arrive_pos_tol": 0.02,
    "arrive_ang_tol_deg": 5.0,
    "still_vel": 0.002,
    "min_motion_time": 1.2,
    "arrive_stable": 0.4,
    "motion_timeout": 30.0,
    "via_step_deg": 60.0,
    "max_wind_deg": 190.0,
    "via_tol": 0.03,
    "start_delay": 3.0,
    "settle_time": 0.3,
    "measure_window": 1.0,
    "final_measure_window": 1.0,          # finestra di misura della tappa finale (foto): piu' frame, normale meno rumorosa
    "min_frames": 5,
    "verify_pos_tol": 0.005,
    "verify_ang_tol_deg": 8.0,
    "orient_closest_stage": True,         # normale dalle sole pose stereo della tappa piu' vicina
    "min_stereo_frames": 3,               # pose stereo vicine della tappa finale per fidarsi della sola normale stereo
    "verify_ang_tol_mono_deg": 2.0,       # [deg] tolleranza se la normale NON e' stereo e non viene dalle oblique
    "order_by_q1": True,                  # ordine di visita che evita di superare i limiti di q1 (giro della base)
    "q1_limit_deg": 350.0,                # [deg] |q1| massimo ammesso nella simulazione dell'ordine (limite fisico 360)
    "verify_ang_tol_stereo_deg": 0.5,     # [deg] con normale stereo: sopra, correzione di orientamento
    "meas_outlier_deg": 1.0,              # [deg] scarta rilevazioni con normale oltre questo dalla mediana (0 = off)
    "gt_stride": 4,                                        # 4: gt_markers = [id,x,y,yaw,...]; 5: [id,x,y,yaw,z_centro,...] (quota per marker)
    "gt_markers": [-1.0],                                  # [id, x, y, yaw, id, x, y, yaw, ...] (o con z_centro, vedi gt_stride)
    "gt_marker_offset": [-0.016, 0.0, 0.75],               # centro del marker nel frame del modello
    "max_corrections": 2,
    "photo_dir": "~/ros2_ws/src/inspection_results",      # cartella montata dall'host (~/tesi_ws)
    "rate": 20.0,
}


def main(args=None):
    import rclpy
    import cv2
    from aruco_msgs.msg import MarkerArray
    from cv_bridge import CvBridge
    from geometry_msgs.msg import PoseStamped
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import Image, JointState, PointCloud2
    from std_msgs.msg import Float64MultiArray, String
    from tf2_ros import Buffer, TransformListener

    def tf_to_T(tf):
        t, q = tf.transform.translation, tf.transform.rotation
        return make_T(quat_to_mat(q.x, q.y, q.z, q.w), [t.x, t.y, t.z])

    class InspectionNode(Node):
        def __init__(self):
            super().__init__("inspection_node")
            self.p = {k: self.declare_parameter(k, v).value for k, v in DEFAULTS.items()}
            self.p["photo_dir"] = os.path.expanduser(self.p["photo_dir"])
            run = time.strftime("%Y%m%d_%H%M%S")
            self.run_dir = os.path.join(self.p["photo_dir"], run)
            os.makedirs(self.run_dir, exist_ok=True)
            # la cartella sta dentro src/: COLCON_IGNORE dice a colcon di non esplorarla
            ignore = os.path.join(self.p["photo_dir"], "COLCON_IGNORE")
            if not os.path.exists(ignore):
                open(ignore, "w").close()

            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self)
            self.bridge = CvBridge()
            self.last_image = None
            self.q = None
            self.target_pub = self.create_publisher(PoseStamped, self.p["target_topic"], 10)
            self.state_pub = self.create_publisher(String, "/inspection/state", 10)
            self.create_subscription(MarkerArray, self.p["markers_topic"], self.on_markers, 10)
            self.create_subscription(JointState, "/joint_states", self.on_joints, qos_profile_sensor_data)
            self.q_cmd = None
            self.q_cmd_t = None
            self.create_subscription(Float64MultiArray, self.p["track_cmd_topic"], self.on_cmd, 10)
            self.create_subscription(Image, self.p["image_topic"], self.on_image,
                                     qos_profile_sensor_data)
            self._cloud = None
            self._cloud_ver = 0
            self._cloud_t = time.monotonic()      # alla partenza: eta' della mappa = tempo dall'avvio
            if self.p["use_pointcloud"]:
                self.create_subscription(PointCloud2, self.p["cloud_map_topic"], self.on_cloud_map, 1)

            self.logic = InspectionLogic(self.p, self)
            self.create_timer(1.0 / self.p["rate"], self.logic.tick)
            self.get_logger().info(f"inspection_node avviato, foto e rapporto in {self.run_dir}")

        # ---- interfaccia usata da InspectionLogic ----
        def now(self):
            return self.get_clock().now().nanoseconds * 1e-9

        def ready(self):
            """Il clik_node e' in ascolto su /clik/target_pose."""
            return self.target_pub.get_subscription_count() > 0

        def on_joints(self, msg):
            names = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
                     "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
            try:
                self.q = np.array([msg.position[msg.name.index(n)] for n in names])
                self.q_t = time.monotonic()      # orologio di sistema: con use_sim_time il tempo del nodo puo' non essere sincronizzato
            except ValueError:
                pass

        def on_cloud_map(self, msg):
            n = msg.width * msg.height
            if n:
                buf = np.frombuffer(msg.data, dtype=np.uint8).reshape(n, msg.point_step)
                offs = {f.name: f.offset for f in msg.fields}
                self._cloud = np.stack([buf[:, offs[k]:offs[k] + 4].copy().view("<f4").reshape(n)
                                        for k in ("x", "y", "z")], axis=1).astype(float)
            else:
                self._cloud = np.zeros((0, 3))
            self._cloud_ver += 1
            self._cloud_t = time.monotonic()

        def cloud_map(self):
            """(punti (N,3) in base_link, versione) dell'ultima mappa ostacoli, o None se mai arrivata."""
            return None if self._cloud is None else (self._cloud, self._cloud_ver)

        def cloud_age(self):
            """Secondi dall'ultima mappa (o dall'avvio se non e' mai arrivata)."""
            return time.monotonic() - self._cloud_t

        def on_cmd(self, msg):
            if len(msg.data) >= 6:
                self.q_cmd = np.array(msg.data[:6], float)
                self.q_cmd_t = time.monotonic()

        def joint_cmd(self):
            """(ultimo comando di posizione dei giunti [rad], eta' [s]) o None se non e' mai arrivato."""
            if self.q_cmd is None:
                return None
            return self.q_cmd, time.monotonic() - max(self.q_cmd_t, getattr(self, "_grace_t", 0.0))

        def joint_age(self):
            """Secondi dall'ultimo /joint_states (None se mai arrivato)."""
            if getattr(self, "q_t", None) is None:
                return None
            return time.monotonic() - max(self.q_t, getattr(self, "_grace_t", 0.0))

        def note_blocked(self):
            """Chiamato dopo un ciclo lungo: i callback non erano serviti, le 'eta'' ripartono da adesso."""
            self._grace_t = time.monotonic()

        def hold(self):
            """Mantiene la posa attuale: bersaglio del CLIK = posa reale."""
            cam = self.cam_pose()
            if cam is not None:
                self.send_target(cam)

        def joint_pos(self):
            """Giunti attuali [rad] (ordine UR) o None se /joint_states non e' arrivato."""
            return self.q

        def cam_pose(self):
            try:
                tf = self.tf_buffer.lookup_transform(
                    self.p["base_frame"], self.p["camera_frame"], Time())
                return tf_to_T(tf)
            except Exception:
                return None

        def send_target(self, T):
            msg = PoseStamped()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = self.p["base_frame"]
            msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = map(float, T[:3, 3])
            q = mat_to_quat(T[:3, :3])
            (msg.pose.orientation.x, msg.pose.orientation.y,
             msg.pose.orientation.z, msg.pose.orientation.w) = map(float, q)
            self.target_pub.publish(msg)

        def save_photo(self, name, roll_deg=0.0):
            """Salva l'ultima immagine. Se la camera e' ruotata di roll_deg attorno all'asse ottico (posa di ripiego, perche'
            con roll 0 non esiste soluzione), la scena appare ruotata di roll_deg in senso antiorario: l'immagine raddrizzata
            (rotazione oraria di roll_deg, tela allargata) prende il nome della foto e l'originale diventa name_originale.png."""
            if self.last_image is None:
                return ""
            path = os.path.join(self.run_dir, name + ".png")
            if self.p["photo_derotate"] and abs(roll_deg) > 1.0:
                cv2.imwrite(os.path.join(self.run_dir, name + "_originale.png"), self.last_image)
                cv2.imwrite(path, derotate_image(self.last_image, roll_deg))
                return path
            cv2.imwrite(path, self.last_image)
            return path

        def write_csv(self, name, rows):
            path = os.path.join(self.run_dir, name)
            if rows:
                with open(path, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    w.writeheader()
                    w.writerows(rows)
            return path

        def write_report(self, rows):
            if rows:
                path = self.write_csv("rapporto.csv", rows)
                self.get_logger().info(f"Rapporto salvato in {path}")

        def log(self, msg):
            self.get_logger().info(msg)

        def state(self, msg):
            self.get_logger().info(f"[stato] {msg}")
            self.state_pub.publish(String(data=msg))

        def ctrl_from_detection(self, frame):
            """Trasformata fissa camera_frame <- frame delle rilevazioni (frame ottico sinistro).
            None se coincidono, False se la TF non e' ancora disponibile."""
            if frame == self.p["camera_frame"]:
                return None
            if getattr(self, "_T_cf", None) is None:
                try:
                    self._T_cf = tf_to_T(self.tf_buffer.lookup_transform(self.p["camera_frame"], frame, Time()))
                    self.get_logger().info(
                        f"Frame controllato '{self.p['camera_frame']}': rilevazioni in '{frame}' "
                        f"(spostamento {np.round(self._T_cf[:3, 3], 4)} m)")
                except Exception:
                    return False
            return self._T_cf

        # ---- callback ----
        def on_image(self, msg):
            self.last_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

        def on_markers(self, msg):
            if not msg.markers:
                return
            frame = msg.header.frame_id or self.p["camera_frame"]
            try:     # posa della camera all'istante dello scatto
                T_bc = tf_to_T(self.tf_buffer.lookup_transform(
                    self.p["base_frame"], frame, Time.from_msg(msg.header.stamp)))
            except Exception:
                # TF non ancora disponibile per quell'istante: si usa l'ultima. Le rilevazioni
                # vengono usate solo a braccio fermo, quindi la differenza e' trascurabile.
                try:
                    T_bc = tf_to_T(self.tf_buffer.lookup_transform(
                        self.p["base_frame"], frame, Time()))
                except Exception:
                    return
            T_cf = self.ctrl_from_detection(frame)
            if T_cf is False:
                return
            t = Time.from_msg(msg.header.stamp).nanoseconds * 1e-9
            for m in msg.markers:
                q, pp = m.pose.pose.orientation, m.pose.pose.position
                vals = [q.x, q.y, q.z, q.w, pp.x, pp.y, pp.z]
                if not all(math.isfinite(v) for v in vals) or (q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w) < 1e-9:
                    continue      # posa non valida (NaN): scartata, non deve entrare nelle medie
                T_cm = make_T(quat_to_mat(q.x, q.y, q.z, q.w), [pp.x, pp.y, pp.z])
                # posa del marker nel frame CONTROLLATO dal CLIK (camera_frame, es. il centro della
                # ZED): la verifica alla tappa finale e l'angolo di vista si misurano da li'
                T_ctrl_m = T_cf @ T_cm if T_cf is not None else T_cm
                self.logic.on_detection(t, int(m.id), T_bc @ T_cm, T_ctrl_m, stereo=m.confidence >= 0.99)

    rclpy.init(args=args)
    node = InspectionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()