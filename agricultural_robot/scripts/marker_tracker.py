#!/usr/bin/env python3
"""
marker_tracker: inseguimento di un marker ArUco in movimento (mese 3).

Il nodo segue un marker scelto (marker_id) tenendo la camera a `standoff` metri (0.30 m) puntata
sul suo centro, e pubblica l'obiettivo su /clik/track_pose: il clik_node lo insegue con il filtro
del secondo ordine (modalita' inseguimento). La stima del marker NON viene passata grezza al CLIK:

  - POSIZIONE del marker: filtro passa-basso del primo ordine (pos_tau) + zona morta (deadband):
    il braccio non insegue il rumore della stima;
  - ORIENTAMENTO del marker (la normale): vista quasi frontale, la normale stimata da un singolo
    marker ha un errore di 6-8 gradi con segno che cambia (ambiguita' IPPE); passata frame per
    frame sposta la posa di foto di ~3 cm a ogni salto e il braccio oscilla. Percio' la normale
    si stima con due viste OBLIQUE (+-acquire_angle_deg, come le viste oblique dell'ispezione),
    poi la camera si porta PERPENDICOLARE (view_angle_deg = 0) e insegue. Le viste frontali
    muovono la normale solo oltre una zona morta di follow_deg (cartello che ruota); finita la
    rotazione, la stima obliqua si ripete;
  - FILTRO (filter_type): "lowpass" (predefinito) = passa-basso del primo ordine come sopra;
    "kalman" = filtro di Kalman posizione-velocita' (modello a velocita' costante, un filtro per asse):
    predice tra un'immagine e l'altra, pesa la misura per la distanza camera-marker (kf_dist_scale),
    scarta le misure che l'innovazione giudica anomale (kf_gate) e fornisce la velocita' per l'anticipo
    senza un filtro a parte. Con le pose STEREO anche l'orientamento passa da un Kalman (stato: rotazione
    e velocita' angolare, errore moltiplicativo nel frame base): la velocita' angolare stimata serve per
    anticipare la rotazione (lead_ori_time) attorno al centro del marker, e la camera ruota e trasla
    insieme al cartello. Con le pose mono resta la logica descritta sotto;
  - ANTICIPO: la velocita' del marker viene stimata e l'obiettivo spostato di lead_time * v,
    per compensare il ritardo 2 v / w del filtro del CLIK (+ v * pos_tau del passa-basso);
  - POSE STEREO (aruco_detector con stereo: true, confidence 1.0): la normale e' precisa anche di
    fronte, quindi le viste oblique si saltano e la normale si aggiorna in continuo (ori_tau_oblique);
    le pose mono (confidence 0.5) seguono la logica sopra;
  - POSA DELLA CAMERA all'istante dell'immagine (TF con lo stamp del messaggio): la stima del
    marker in base_link non dipende da come si muove la camera dopo lo scatto;
  - salti piu' grandi di max_jump (posizione) o ori_outlier_deg (orientamento) vengono scartati;
  - marker perso per piu' di lost_timeout: non si pubblica piu' nulla e il CLIK resta
    sull'ultimo obiettivo; quando il marker ricompare si riprende.

Valutazione (simulazione): se marker_mover pubblica la posa vera del cartello su
/marker_mover/true_pose, il nodo scrive a 15 Hz un CSV con l'errore vero tra la camera e la posa
di foto ideale (posizione, laterale, distanza, angolo) e l'errore della stima del marker.

Riepilogo: quando marker_mover finisce (/marker_mover/finished) o il nodo viene interrotto (Ctrl+C) il CSV
viene chiuso e accanto ad esso si scrive tracking_<data_ora>_riepilogo.txt con media, RMS, 95 percentile e
massimo degli errori nella fase di moto (esclusi i primi summary_skip secondi di moto), la percentuale di
tempo in cui il marker era visto, le perdite e i riagganci. Lo stesso testo e' scritto nel log.

Ingressi : /aruco/markers (aruco_msgs/MarkerArray), TF, /marker_mover/true_pose e /marker_mover/finished (opzionali)
Uscite   : /clik/track_pose (PoseStamped in base_link), /tracker/marker_pose (stima filtrata),
           ~/ros2_ws/src/inspection_results/tracking_<data_ora>.csv
"""

import csv
import math
import os
import time

import numpy as np

# ===================================================================================
# Geometria (numpy, senza ROS): trasformazioni 4x4 e quaternioni (x, y, z, w)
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
        return np.array([(R[2, 1] - R[1, 2]) * s, (R[0, 2] - R[2, 0]) * s, (R[1, 0] - R[0, 1]) * s, 0.25 / s])
    if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        return np.array([0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s])
    if R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        return np.array([(R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s])
    s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
    return np.array([(R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s, (R[1, 0] - R[0, 1]) / s])


def make_T(R, p):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def quat_angle(q1, q2):
    """Angolo [rad] tra due rotazioni date come quaternioni unitari."""
    d = abs(float(np.dot(q1, q2)))
    return 2.0 * math.acos(min(1.0, d))


def rotvec_to_mat(v):
    """Vettore di rotazione (asse * angolo) -> matrice di rotazione (Rodrigues)."""
    th = float(np.linalg.norm(v))
    K = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    if th < 1e-9:
        return np.eye(3) + K
    return np.eye(3) + (math.sin(th) / th) * K + ((1.0 - math.cos(th)) / (th * th)) * (K @ K)


def mat_to_rotvec(R):
    """Matrice di rotazione -> vettore di rotazione (angolo in [0, pi])."""
    x, y, z, w = mat_to_quat(R)
    if w < 0.0:
        x, y, z, w = -x, -y, -z, -w
    n = math.sqrt(x * x + y * y + z * z)
    if n < 1e-12:
        return np.zeros(3)
    return (2.0 * math.atan2(n, w) / n) * np.array([x, y, z])


def slerp(q1, q2, a):
    """Interpolazione sferica da q1 (a = 0) a q2 (a = 1), sul cammino piu' breve."""
    q2 = q2 if np.dot(q1, q2) >= 0 else -q2
    d = min(1.0, float(np.dot(q1, q2)))
    th = math.acos(d)
    if th < 1e-6:
        q = q1 + a * (q2 - q1)
    else:
        q = (math.sin((1 - a) * th) * q1 + math.sin(a * th) * q2) / math.sin(th)
    return q / np.linalg.norm(q)


def mean_quat(qs):
    q0 = qs[0]
    acc = np.zeros(4)
    for q in qs:
        acc += q if np.dot(q, q0) >= 0 else -q
    return acc / np.linalg.norm(acc)


# ===================================================================================
# Logica (senza ROS)
# ===================================================================================

class TrackerLogic:
    """Stima filtrata del marker e obiettivo della camera. Si chiama on_detection() per ogni
    rilevazione del marker scelto; restituisce l'obiettivo T_base_cam da pubblicare (o None).

    Fasi:  AGGANCIO   media delle prime init_frames rilevazioni
           STIMA      (acquire_angle_deg > 0) la camera guarda il marker da +a e poi da -a gradi:
                      la normale e' la media delle viste oblique (affidabili, errori opposti che
                      si compensano). Come le viste oblique di inspection_node.
           INSEGUE    camera a view_angle_deg (0 = perpendicolare). Le viste frontali muovono
                      la normale solo se la loro media (monitor_tau) se ne allontana di piu' di
                      follow_deg (cartello che ruota): il rumore IPPE resta nella zona morta.
                      Finita una rotazione seguita di piu' di reacquire_deg, si ripete la STIMA."""

    def __init__(self, p, log=print):
        self.p = p
        self.log = log
        self.init_p, self.init_q = [], []   # osservazioni dell'avvio
        self.est_p = None                   # posizione filtrata del marker (base_link)
        self.est_q = None                   # orientamento del marker usato per l'obiettivo
        self.mon_q = None                   # media lenta delle viste frontali (solo controllo)
        self.pub_p = None                   # posizione "pubblicata" (dopo la zona morta)
        self.pub_q = None
        self.t_last = None                  # istante dell'ultima rilevazione usata
        self.rejected = 0                   # rilevazioni scartate come salti
        self.rej_run = 0                    # scarti consecutivi (per il riaggancio)
        self.resets = 0                     # numero di riagganci da zero
        self.est_v = np.zeros(3)            # velocita' stimata del marker (per l'anticipo)
        self.kf_x = None                    # Kalman: stato (3, 2) = [posizione, velocita'] per asse
        self.kf_P = None                    # Kalman: covarianza (3, 2, 2)
        self.kf_pred = None                 # Kalman: predizione dell'istante corrente
        self.kf_rejected = 0                # Kalman: misure scartate dall'innovazione
        self.ko_R = None                    # Kalman orientamento: rotazione nominale (marker in base_link)
        self.ko_w = np.zeros(3)             # velocita' angolare stimata [rad/s] (frame base)
        self.ko_P = None                    # covarianza 6x6 [errore di rotazione, errore di velocita']
        self.kf_ori_rejected = 0            # misure di orientamento scartate dall'innovazione
        self.R_M_C = quat_to_mat(*p["standoff_quat"])
        self.phase = "aggancio"
        self.view_cmd = 0.0                 # [deg] direzione di vista comandata
        self.steps, self.step, self.t_step = [], 0, 0.0
        self.samples, self.step_samples = [], 0
        self.t_track = 0.0
        self.acquisitions = 0

    def ready(self):
        return self.pub_p is not None

    def _reset(self, why):
        """Riparte dall'AGGANCIO: la stima precedente non e' piu' affidabile (marker perso o
        spostato di molto). Finche' non si sono raccolte init_frames rilevazioni non si
        pubblica nulla e il CLIK resta sull'ultimo obiettivo."""
        self.log(f"Riaggancio da zero ({why})")
        self.init_p, self.init_q, self.init_rel = [], [], 0
        self.est_p = self.est_q = self.mon_q = self.pub_p = self.pub_q = None
        self.est_v = np.zeros(3)
        self.kf_x = self.kf_P = self.kf_pred = None
        self.ko_R = self.ko_P = None
        self.ko_w = np.zeros(3)
        self.phase, self.view_cmd = "aggancio", 0.0
        self.rej_run = 0
        self.resets += 1

    def marker_pose(self):
        return make_T(quat_to_mat(*self.pub_q), self.pub_p) if self.ready() else None

    def target(self):
        """Posa desiderata della camera: standoff metri davanti al marker, ruotata di view_cmd
        gradi attorno alla verticale che passa per il marker (0 = perpendicolare)."""
        if not self.ready():
            return None
        T = self.marker_pose() @ make_T(self.R_M_C, [0.0, 0.0, self.p["standoff"]])
        th = math.radians(self.view_cmd)
        if th != 0.0:
            R = rot_z(th)
            T = make_T(R @ T[:3, :3], self.pub_p + R @ (T[:3, 3] - self.pub_p))
        # anticipo sulla rotazione (solo Kalman): obiettivo ruotato di lead_ori_time * omega attorno al centro
        # del marker, cosi' la camera ruota e trasla insieme al cartello (la rotazione sposta la posa di foto)
        if self._use_kf() and self.p["lead_ori_time"] > 0.0 and self.ko_R is not None \
                and np.linalg.norm(self.ko_w) > self.p["lead_ori_min_w"]:
            Rl = rotvec_to_mat(self.p["lead_ori_time"] * self.ko_w)
            T = make_T(Rl @ T[:3, :3], self.pub_p + Rl @ (T[:3, 3] - self.pub_p))
        # anticipo: obiettivo spostato di lead_time * velocita' stimata. Il filtro del CLIK
        # (poli doppi in -w) resta indietro di 2 v / w e il passa-basso di v * pos_tau:
        # con lead_time = 2 / w + pos_tau il ritardo a velocita' costante si annulla.
        if self.p["lead_time"] > 0.0 and np.linalg.norm(self.est_v) > self.p["lead_min_vel"]:
            T[:3, 3] += self.p["lead_time"] * self.est_v
        return T

    # ---------------------------------------------------------------------------------
    def _start_acquire(self, t, why):
        a = abs(self.p["acquire_angle_deg"])
        if a <= 0.0:
            self._start_track(t)
            return
        self.phase, self.steps, self.step = "stima", [a, -a], 0
        self.t_step, self.samples, self.step_samples = t, [], 0
        self.view_cmd = self.steps[0]
        self.acquisitions += 1
        self.log(f"Stima della normale ({why}): viste oblique a +-{a:.0f} gradi")

    def _start_track(self, t):
        self.phase, self.view_cmd, self.t_track = "insegue", self.p["view_angle_deg"], t
        self.mon_q = self.est_q.copy()
        self.followed, self.t_followed = 0.0, t

    def _acquire(self, t, q, view):
        a = abs(self.steps[self.step])
        # campione valido: camera ferma nella vista obliqua (dopo acquire_settle dal comando)
        if t - self.t_step >= self.p["acquire_settle"] and abs(view - a) < self.p["acquire_tol_deg"]:
            self.samples.append(q)
            self.step_samples += 1
        done = t - self.t_step >= self.p["acquire_settle"] + self.p["acquire_time"] and self.step_samples >= self.p["acquire_min_samples"]
        if not (done or t - self.t_step > self.p["acquire_timeout"]):
            return
        self.step += 1
        self.t_step, self.step_samples = t, 0
        if self.step < len(self.steps):
            self.view_cmd = self.steps[self.step]
            return
        if self.samples:
            old = self.est_q
            self.est_q = mean_quat(self.samples)
            self.pub_q = self.est_q.copy()
            n = quat_to_mat(*self.est_q)[:, 2]
            self.log(f"Normale stimata da {len(self.samples)} viste oblique: {np.round(n, 3)} "
                     f"(correzione {math.degrees(quat_angle(old, self.est_q)):.1f} gradi). Inseguo a "
                     f"{self.p['view_angle_deg']:.0f} gradi")
        else:
            self.log("Stima della normale: nessuna vista obliqua valida, tengo la stima precedente")
        self._start_track(t)

    # ---------------------------------------------------------------------------------
    # Filtro di Kalman posizione-velocita' (un filtro per asse, modello a velocita' costante)
    # ---------------------------------------------------------------------------------
    def _use_kf(self):
        return str(self.p.get("filter_type", "lowpass")).lower() == "kalman"

    def _kf_init(self, p0):
        self.kf_x = np.stack([p0, np.zeros(3)], axis=1)               # (3, 2)
        P0 = np.diag([self.p["kf_sigma_pos0"] ** 2, self.p["kf_sigma_vel0"] ** 2])
        self.kf_P = np.repeat(P0[None, :, :], 3, axis=0)              # (3, 2, 2)

    def _kf_predict(self, dt):
        """Predizione a velocita' costante; la rampa di accelerazione e' il rumore di processo
        (accelerazione bianca di scarto kf_sigma_acc [m/s^2]): Q = sigma_a^2 g g^T, g = [dt^2/2, dt]."""
        F = np.array([[1.0, dt], [0.0, 1.0]])
        g = np.array([0.5 * dt * dt, dt])
        Q = (self.p["kf_sigma_acc"] ** 2) * np.outer(g, g)
        x = self.kf_x @ F.T                                           # (3, 2)
        P = np.einsum("ij,ajk,lk->ail", F, self.kf_P, F) + Q          # F P F^T + Q
        return x, P

    def _kf_meas_var(self, dist):
        """Varianza della misura: l'errore stereo cresce con la distanza (kf_dist_scale = 1: (d/standoff)^2)."""
        s = self.p["kf_sigma_meas"]
        if self.p.get("kf_dist_scale", True) and dist is not None and dist > 0.0:
            s *= max(1.0, dist / max(1e-6, self.p["standoff"])) ** 2
        return s * s

    def _kf_gate_ok(self, p, dt, dist):
        """Predice all'istante della misura e controlla l'innovazione (NIS per asse <= kf_gate^2).
        La predizione resta in kf_pred per l'aggiornamento (o per procedere a vuoto se la misura e' scartata)."""
        self.kf_pred = self._kf_predict(dt)
        x, P = self.kf_pred
        S = P[:, 0, 0] + self._kf_meas_var(dist)
        y = p - x[:, 0]
        gate = self.p["kf_gate"]
        return gate <= 0.0 or bool(np.all(y * y / S <= gate * gate))

    def _kf_update(self, p, dist):
        x, P = self.kf_pred
        Rm = self._kf_meas_var(dist)
        S = P[:, 0, 0] + Rm                                           # (3,)
        K = P[:, :, 0] / S[:, None]                                   # (3, 2)
        y = p - x[:, 0]
        self.kf_x = x + K * y[:, None]
        # forma di Joseph, stabile: (I - K H) P (I - K H)^T + K R K^T
        for a in range(3):
            IKH = np.eye(2) - np.outer(K[a], [1.0, 0.0])
            self.kf_P[a] = IKH @ P[a] @ IKH.T + Rm * np.outer(K[a], K[a])
        self.est_p = self.kf_x[:, 0].copy()
        self.est_v = self.kf_x[:, 1].copy()

    # ---------------------------------------------------------------------------------
    # Kalman sull'orientamento (errore moltiplicativo, R_vera = exp(dtheta) R_nominale, nel frame base)
    # ---------------------------------------------------------------------------------
    def _ko_init(self, R):
        self.ko_R = R.copy()
        self.ko_w = np.zeros(3)
        s_a, s_w = math.radians(self.p["kf_ori_sigma_ang0"]), self.p["kf_ori_sigma_w0"]
        self.ko_P = np.diag([s_a ** 2] * 3 + [s_w ** 2] * 3)

    def _ko_step(self, Rm, dt):
        """Predizione a velocita' angolare costante (accelerazione angolare bianca kf_ori_sigma_acc [rad/s^2])
        e aggiornamento con la rotazione misurata Rm. Misure con innovazione oltre kf_ori_gate: solo predizione."""
        if self.ko_R is None:
            self._ko_init(quat_to_mat(*self.est_q) if self.est_q is not None else Rm)
        I3 = np.eye(3)
        F = np.block([[I3, dt * I3], [np.zeros((3, 3)), I3]])
        Q = (self.p["kf_ori_sigma_acc"] ** 2) * np.block([
            [0.25 * dt ** 4 * I3, 0.5 * dt ** 3 * I3], [0.5 * dt ** 3 * I3, dt ** 2 * I3]])
        R_pred = rotvec_to_mat(self.ko_w * dt) @ self.ko_R
        P = F @ self.ko_P @ F.T + Q
        z = mat_to_rotvec(Rm @ R_pred.T)                       # innovazione (rotazione misurata - predetta)
        r = math.radians(self.p["kf_ori_sigma_meas"]) ** 2
        S = P[:3, :3] + r * I3
        gate = self.p["kf_ori_gate"]
        if gate > 0.0 and np.any(z * z / np.diag(S) > gate * gate):
            self.kf_ori_rejected += 1
            self.ko_R, self.ko_P = R_pred, P
            return
        K = P[:, :3] @ np.linalg.inv(S)                        # (6, 3)
        dx = K @ z
        self.ko_R = rotvec_to_mat(dx[:3]) @ R_pred
        self.ko_w = self.ko_w + dx[3:]
        IKH = np.eye(6) - np.hstack([K, np.zeros((6, 3))])
        self.ko_P = IKH @ P @ IKH.T + r * (K @ K.T)

    # ---------------------------------------------------------------------------------
    def on_detection(self, t, T_bm, T_cm, reliable=False):
        """reliable = posa STEREO (aruco_detector, confidence 1.0): normale precisa anche di
        fronte, quindi niente viste oblique e normale aggiornata in continuo (ori_tau_oblique)."""
        p = T_bm[:3, 3]
        q = mat_to_quat(T_bm[:3, :3])
        view = math.degrees(math.acos(max(-1.0, min(1.0, -float(T_cm[2, 2])))))
        dist = float(np.linalg.norm(T_cm[:3, 3]))

        # ---- aggancio: media delle prime init_frames rilevazioni ----
        if self.est_p is None:
            self.init_p.append(p)
            self.init_q.append(q)
            self.init_rel = getattr(self, "init_rel", 0) + int(reliable)
            if len(self.init_p) < self.p["init_frames"]:
                return None
            self.est_p = np.mean(self.init_p, axis=0)
            self.est_q = mean_quat(self.init_q)
            self.pub_p, self.pub_q = self.est_p.copy(), self.est_q.copy()
            self.t_last = t
            if self._use_kf():
                self._kf_init(self.est_p)
            self.log(f"Marker {self.p['marker_id']} agganciato: {np.round(self.est_p, 3)} "
                     f"(media di {len(self.init_p)} immagini)")
            if self.init_rel * 2 > len(self.init_p):     # pose stereo: la normale e' gia' buona
                self.log("Pose stereo: normale affidabile anche di fronte, nessuna vista obliqua")
                self._start_track(t)
            else:
                self._start_acquire(t, "avvio")
            return self.target()

        # ---- marker perso a lungo E riapparso lontano dalla stima: la stima e' vecchia, si riparte dall'aggancio.
        #      (Un buco di rilevazioni da solo non basta: se il marker e' ancora li' si continua senza fermarsi.)
        far = np.linalg.norm(p - self.est_p) > self.p["max_jump"] or \
            math.degrees(quat_angle(q, self.est_q)) > self.p["ori_outlier_deg"]
        if far and t - self.t_last > self.p["reacquire_gap"]:
            self._reset(f"nessuna rilevazione per {t - self.t_last:.1f} s e marker riapparso lontano")
            return self.on_detection(t, T_bm, T_cm, reliable)

        dt = max(1e-3, t - self.t_last) if t > self.t_last else 1e-3
        self.t_last = t

        # ---- scarto dei salti (rilevazioni sbagliate); con il Kalman anche l'innovazione anomala ----
        kf_bad = False
        if self._use_kf():
            if self.kf_x is None:
                self._kf_init(self.est_p)
            kf_bad = not self._kf_gate_ok(p, dt, dist)
        if np.linalg.norm(p - self.est_p) > self.p["max_jump"] or kf_bad or \
                math.degrees(quat_angle(q, self.est_q)) > self.p["ori_outlier_deg"]:
            if self._use_kf() and self.kf_pred is not None:        # il tempo passa: si procede con la predizione
                self.kf_x, self.kf_P = self.kf_pred
                self.est_p = self.kf_x[:, 0].copy()
                self.est_v = self.kf_x[:, 1].copy()
                self.kf_rejected += int(kf_bad)
                # anche con la misura scartata l'obiettivo segue la predizione (altrimenti resta fermo
                # mentre il cartello avanza)
                if np.linalg.norm(self.est_p - self.pub_p) > self.p["deadband"]:
                    self.pub_p = self.est_p.copy()
            self.rejected += 1
            self.rej_run += 1
            # molte rilevazioni di seguito concordi ma lontane dalla stima: il marker si e' spostato davvero
            if self.rej_run >= self.p["max_rejects"]:
                self._reset(f"{self.rej_run} rilevazioni di seguito oltre i limiti di salto")
                return self.on_detection(t, T_bm, T_cm, reliable)
            return self.target()
        self.rej_run = 0

        if self._use_kf():
            # ---- posizione e velocita': Kalman (la predizione e' gia' stata fatta nel controllo dell'innovazione) ----
            self._kf_update(p, dist)
        else:
            # ---- posizione: passa-basso del primo ordine, alpha = 1 - exp(-dt / tau) ----
            a_p = 1.0 - math.exp(-dt / self.p["pos_tau"])
            old = self.est_p
            self.est_p = self.est_p + a_p * (p - self.est_p)

            # ---- velocita': derivata della stima filtrata, filtrata a sua volta (vel_tau) ----
            a_v = 1.0 - math.exp(-dt / self.p["vel_tau"])
            self.est_v = self.est_v + a_v * ((self.est_p - old) / dt - self.est_v)

        # ---- orientamento ----
        oblique = view >= self.p["min_view_angle_deg"]
        if not (reliable and self._use_kf()) or self.phase == "stima":
            self.ko_R = None                        # il Kalman dell'orientamento riparte da est_q
            self.ko_w = np.zeros(3)
        if reliable:                               # STEREO: aggiornamento continuo
            if self.phase != "stima":
                if self._use_kf():
                    self._ko_step(T_bm[:3, :3], dt)
                    self.est_q = mat_to_quat(self.ko_R)
                else:
                    self.est_q = slerp(self.est_q, q, 1.0 - math.exp(-dt / self.p["ori_tau_oblique"]))
                if self.mon_q is not None:
                    self.mon_q = self.est_q.copy()
                self.followed = 0.0
        elif self.p["acquire_angle_deg"] <= 0.0:     # senza fase STIMA: obliqua veloce, frontale lenta
            tau = self.p["ori_tau_oblique"] if oblique else self.p["ori_tau_frontal"]
            self.est_q = slerp(self.est_q, q, 1.0 - math.exp(-dt / tau))
        elif self.phase == "stima":                # puntamento durante la stima (la media e' alla fine)
            if oblique:
                self.est_q = slerp(self.est_q, q, 1.0 - math.exp(-dt / self.p["ori_tau_oblique"]))
        elif not oblique:                          # INSEGUE: normale ferma, le viste frontali
            #                                        servono solo a controllare se il cartello ruota.
            # (Non si usano nemmeno le viste "oblique" in inseguimento: una vista quasi frontale con
            #  il salto IPPE di 6-8 gradi puo' sembrare obliqua e sporcare la normale.)
            self.mon_q = slerp(self.mon_q, q, 1.0 - math.exp(-dt / self.p["monitor_tau"]))
            # zona morta sull'orientamento: finche' la media frontale resta entro follow_deg dalla
            # normale, la normale non si muove (il rumore IPPE resta li' dentro); se il cartello
            # ruota e la media esce, la normale la segue tenendosi sul bordo della zona morta.
            dev = math.degrees(quat_angle(self.mon_q, self.est_q))
            if self.p["follow_deg"] > 0.0 and dev > self.p["follow_deg"]:
                old_q = self.est_q
                self.est_q = slerp(self.est_q, self.mon_q, 1.0 - self.p["follow_deg"] / dev)
                self.followed += math.degrees(quat_angle(old_q, self.est_q))
                self.t_followed = t
            # rotazione finita (la normale non si e' mossa per reacquire_quiet secondi) dopo averla
            # seguita per piu' di reacquire_deg: la stima seguita dalle viste frontali e' approssimata
            # (resta sul bordo della zona morta), quindi si rifa' la stima con le viste oblique
            if self.p["reacquire_deg"] > 0.0 and self.followed > self.p["reacquire_deg"] \
                    and t - self.t_followed > self.p["reacquire_quiet"]:
                self._start_acquire(t, f"cartello ruotato di ~{self.followed:.0f} gradi")

        if self.phase == "stima":
            self._acquire(t, q, view)

        # ---- zona morta: l'obiettivo cambia solo se la stima si e' spostata abbastanza ----
        if np.linalg.norm(self.est_p - self.pub_p) > self.p["deadband"] or \
                math.degrees(quat_angle(self.est_q, self.pub_q)) > self.p["deadband_deg"]:
            self.pub_p, self.pub_q = self.est_p.copy(), self.est_q.copy()
        return self.target()


def true_photo_pose(p, x, y, yaw, view=False):
    """Centro e normale del marker vero (modello in x, y, yaw nel mondo) e posa di foto ideale.
    Con view=True la direzione di vista e' la normale ruotata di view_angle_deg (vista obliqua)."""
    R = rot_z(yaw)
    c = np.array([x, y, 0.0]) + R @ np.array(p["gt_marker_offset"])
    n = R @ np.array([-1.0, 0.0, 0.0])
    if view:
        n = rot_z(math.radians(p.get("view_angle_deg", 0.0))) @ n
    return c, n, c + p["standoff"] * n


def tracking_errors(p, T_cam, x, y, yaw):
    """Errori veri della camera rispetto alla posa di foto ideale (direzione di vista voluta)."""
    c, n, ideal = true_photo_pose(p, x, y, yaw, view=True)
    v = T_cam[:3, 3] - c
    along = float(np.dot(v, n))
    lat = v - along * n
    ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(T_cam[:3, 2], -n))))))
    return {
        "err_pos_mm": 1000 * float(np.linalg.norm(T_cam[:3, 3] - ideal)),
        "err_lat_mm": 1000 * float(np.linalg.norm(lat)),
        "err_dist_mm": 1000 * (along - p["standoff"]),
        "err_ang_deg": ang}


def summarize(rows, t_move0, t_end, skip, extra=None):
    """Riepilogo degli errori. rows: (t, visto, err_pos, err_lat, err_dist, err_ang, err_stima) per riga del CSV.
    Statistiche sulle righe con marker visto e t in [t_move0 + skip, t_end] (fase di moto); t_move0 None =
    il cartello non si e' mai mosso: si usano tutte le righe. Restituisce (testo, dizionario)."""
    names = ["err_pos_mm", "err_lat_mm", "err_dist_mm", "err_ang_deg", "err_stima_marker_mm"]
    if not rows:
        return "Nessuna riga registrata: il marker non e' mai stato agganciato o manca la posa vera.", {}
    A = np.array(rows, float)
    t0 = A[0, 0] if t_move0 is None else t_move0 + skip
    t1 = A[-1, 0] if t_end is None else t_end
    win = (A[:, 0] >= t0) & (A[:, 0] <= t1)
    seen = win & (A[:, 1] > 0.5)
    lines = [f"Righe registrate: {len(A)} ({A[0, 0]:.1f}-{A[-1, 0]:.1f} s)",
             f"Finestra di valutazione: t = {t0:.1f}-{t1:.1f} s, {int(win.sum())} righe, marker visto nel "
             f"{100.0 * seen.sum() / max(1, win.sum()):.0f}% del tempo"]
    stats = {}
    if seen.sum() == 0:
        lines.append("Nessuna riga con il marker visto nella finestra: niente statistiche.")
    else:
        lines.append(f"{'errore':<22}{'media':>9}{'RMS':>9}{'95%':>9}{'max':>9}")
        for k, n in enumerate(names):
            v = A[seen, 2 + k]
            st = {"media": float(v.mean()), "rms": float(np.sqrt((v ** 2).mean())),
                  "p95": float(np.percentile(v, 95)), "max": float(v.max())}
            stats[n] = st
            lines.append(f"{n:<22}{st['media']:>9.2f}{st['rms']:>9.2f}{st['p95']:>9.2f}{st['max']:>9.2f}")
    for k, v in (extra or {}).items():
        lines.append(f"{k}: {v}")
    return "\n".join(lines), stats


# ===================================================================================
# Nodo ROS 2
# ===================================================================================

DEFAULTS = {
    "marker_id": 202,
    "base_frame": "base_link",
    "camera_frame": "zed_left_camera_frame_optical",
    "markers_topic": "/aruco/markers",
    "track_topic": "/clik/track_pose",
    "true_pose_topic": "/marker_mover/true_pose",
    "standoff": 0.30,                                    # [m] distanza camera-marker
    "standoff_quat": [0.7071068, 0.7071068, 0.0, 0.0],   # camera nel frame marker (Z cam = -Z marker)
    "view_angle_deg": 0.0,                               # vista durante l'inseguimento (0 = perpendicolare)
    "init_frames": 15,                                   # immagini mediate all'aggancio
    "pos_tau": 0.10,                                     # [s] passa-basso sulla posizione
    "deadband": 0.002,                                   # [m] zona morta sulla posizione
    "filter_type": "lowpass",                            # "lowpass" (pos_tau, vel_tau) | "kalman" (kf_*)
    "kf_sigma_meas": 0.004,                              # [m] scarto della misura alla distanza standoff
    "kf_sigma_acc": 0.10,                                # [m/s^2] rumore di processo (accelerazione bianca)
    "kf_sigma_pos0": 0.02,                               # [m] incertezza iniziale sulla posizione (media dei primi frame)
    "kf_sigma_vel0": 0.10,                               # [m/s] incertezza iniziale sulla velocita'
    "kf_gate": 4.0,                                      # [sigma] soglia sull'innovazione; 0 = nessun controllo
    "kf_ori_sigma_meas": 1.5,                            # [deg] scarto della misura di orientamento (stereo)
    "kf_ori_sigma_acc": 0.10,                            # [rad/s^2] rumore di processo (accelerazione angolare)
    "kf_ori_sigma_ang0": 3.0,                            # [deg] incertezza iniziale sull'orientamento
    "kf_ori_sigma_w0": 0.2,                              # [rad/s] incertezza iniziale sulla velocita' angolare
    "kf_ori_gate": 5.0,                                  # [sigma] soglia sull'innovazione dell'orientamento; 0 = nessuna
    "lead_ori_time": 0.6,                                # [s] anticipo sulla rotazione (solo Kalman); 0 = nessuno
    "lead_ori_min_w": 0.01,                              # [rad/s] sotto: nessun anticipo sulla rotazione
    "kf_dist_scale": True,                               # la varianza della misura cresce con (distanza/standoff)^2
    "vel_tau": 0.5,                                      # [s] filtro sulla velocita' stimata
    "lead_time": 0.6,                                    # [s] anticipo (2/track_omega + pos_tau); 0 = no
    "lead_min_vel": 0.005,                               # [m/s] sotto: nessun anticipo (marker fermo)
    "acquire_angle_deg": 25.0,                           # viste oblique +-a per stimare la normale (0 = no)
    "acquire_settle": 2.0,                               # [s] attesa per arrivare nella vista obliqua
    "acquire_time": 1.5,                                 # [s] raccolta delle immagini in ogni vista
    "acquire_min_samples": 10,                           # immagini valide minime per vista
    "acquire_tol_deg": 5.0,                              # [deg] vista "arrivata" se |angolo - a| < tol
    "acquire_timeout": 10.0,                             # [s] massimo per ogni vista obliqua
    "monitor_tau": 1.0,                                  # [s] media delle viste frontali (inseguimento)
    "follow_deg": 5.0,                                   # [deg] zona morta sulla normale: entro, le viste
                                                         # frontali non la muovono; oltre (cartello che
                                                         # ruota) la normale le segue; 0 = normale ferma
    "reacquire_deg": 2.0,                                # [deg] rotazione seguita oltre la quale, a rotazione
                                                         # finita, si rifa' la stima obliqua; 0 = mai
    "reacquire_quiet": 2.0,                              # [s] "rotazione finita": normale ferma da tanto
    "deadband_deg": 0.5,                                 # [deg] zona morta sull'orientamento pubblicato
    "ori_tau_frontal": 3.0,                              # [s] solo con acquire_angle_deg = 0: viste frontali
    "ori_tau_oblique": 0.5,                              # [s] viste oblique
    "min_view_angle_deg": 15.0,                          # soglia frontale / obliqua
    "max_jump": 0.15,                                    # [m] salto massimo accettato
    "ori_outlier_deg": 25.0,                             # [deg] salto massimo di orientamento
    "lost_timeout": 1.0,                                 # [s] oltre: marker perso
    "tf_retry_time": 0.3,                                # [s] se manca la TF dell'immagine si riprova per tanto
    "reacquire_gap": 2.0,                                # [s] senza rilevazioni oltre: riaggancio da zero
    "max_rejects": 15,                                   # scarti consecutivi oltre i quali si riaggancia (1 s a 15 Hz)
    "gt_marker_offset": [-0.016, 0.0, 0.65],             # centro del marker nel frame del modello
    "log_dir": "~/ros2_ws/src/inspection_results",
    "log_rate": 15.0,                                    # [Hz] righe del CSV di valutazione
    "finished_topic": "/marker_mover/finished",          # fine del moto del cartello: chiude CSV e scrive il riepilogo
    "summary_skip": 5.0,                                 # [s] dall'inizio del moto esclusi dalle statistiche (rampa)
}


def main(args=None):
    import rclpy
    from aruco_msgs.msg import MarkerArray
    from geometry_msgs.msg import PoseStamped
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from rclpy.time import Time
    from std_msgs.msg import Bool
    from tf2_ros import Buffer, TransformListener

    def tf_to_T(tf):
        t, q = tf.transform.translation, tf.transform.rotation
        return make_T(quat_to_mat(q.x, q.y, q.z, q.w), [t.x, t.y, t.z])

    def pose_to_msg(T, frame, stamp):
        msg = PoseStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = frame
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = map(float, T[:3, 3])
        q = mat_to_quat(T[:3, :3])
        (msg.pose.orientation.x, msg.pose.orientation.y,
         msg.pose.orientation.z, msg.pose.orientation.w) = map(float, q)
        return msg

    class MarkerTracker(Node):
        def __init__(self):
            super().__init__("marker_tracker")
            self.p = {k: self.declare_parameter(k, v).value for k, v in DEFAULTS.items()}
            self.logic = TrackerLogic(self.p, log=self.get_logger().info)
            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self)
            self.track_pub = self.create_publisher(PoseStamped, self.p["track_topic"], 1)
            self.est_pub = self.create_publisher(PoseStamped, "/tracker/marker_pose", 1)
            self.create_subscription(MarkerArray, self.p["markers_topic"], self.on_markers, 10)
            self.create_subscription(PoseStamped, self.p["true_pose_topic"], self.on_truth, 10)
            self.create_subscription(
                Bool, self.p["finished_topic"], self.on_finished,
                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                           reliability=ReliabilityPolicy.RELIABLE))
            self.t_seen = None
            self.lost = False
            self.n_lost = 0
            self.n_det = self.n_ok = self.n_tf_wait = self.n_tf_late = self.n_tf_lost = 0
            self.pending = None
            self.truth = None
            self.truth0 = None
            self.t_move0 = None
            self.rows = []
            self.finished = False
            self.csv = None
            self.csv_path = None
            self.t0 = None
            self.create_timer(0.2, self.check_lost)
            self.create_timer(0.02, self.retry_pending)
            self.create_timer(10.0, self.report_counts)
            self.create_timer(1.0 / self.p["log_rate"], self.log_errors)
            self.get_logger().info(
                f"marker_tracker: inseguo il marker {self.p['marker_id']} a {self.p['standoff']:.2f} m "
                f"su {self.p['track_topic']}")

        def now(self):
            return self.get_clock().now().nanoseconds * 1e-9

        def on_markers(self, msg):
            for m in msg.markers:
                if int(m.id) != self.p["marker_id"]:
                    continue
                self.n_det += 1
                if not self.process_marker(msg, m):
                    # niente TF per quell'istante (di solito l'immagine e' piu' nuova dell'ultima TF): si riprova
                    # per poco, senza usare una posa sbagliata
                    self.n_tf_wait += 1
                    self.pending = (msg, m, self.now())
                return

        def retry_pending(self):
            if self.pending is None:
                return
            msg, m, t_in = self.pending
            if self.process_marker(msg, m):
                self.pending = None
                self.n_tf_late += 1
            elif self.now() - t_in > self.p["tf_retry_time"]:
                self.pending = None
                self.n_tf_lost += 1

        def report_counts(self):
            self.get_logger().info(
                f"Rilevazioni del marker {self.p['marker_id']}: {self.n_det} ricevute, {self.n_ok} usate, "
                f"TF in ritardo {self.n_tf_wait} (recuperate {self.n_tf_late}, perse {self.n_tf_lost})")

        def process_marker(self, msg, m):
            """Elabora una rilevazione. False solo se manca la TF dell'istante dell'immagine."""
            q, pp = m.pose.pose.orientation, m.pose.pose.position
            vals = [q.x, q.y, q.z, q.w, pp.x, pp.y, pp.z]
            if not all(math.isfinite(v) for v in vals):
                return True
            frame = msg.header.frame_id or self.p["camera_frame"]
            try:     # posa della camera all'istante dell'immagine
                T_bc = tf_to_T(self.tf_buffer.lookup_transform(
                    self.p["base_frame"], frame, Time.from_msg(msg.header.stamp)))
            except Exception:
                return False
            self.n_ok += 1
            T_cm = make_T(quat_to_mat(q.x, q.y, q.z, q.w), [pp.x, pp.y, pp.z])
            t = Time.from_msg(msg.header.stamp).nanoseconds * 1e-9
            T = self.logic.on_detection(t, T_bc @ T_cm, T_cm, reliable=m.confidence >= 0.99)
            self.t_seen = self.now()
            if self.lost:
                self.lost = False
                self.get_logger().info(f"Marker {self.p['marker_id']} di nuovo visibile: riprendo")
            if T is not None:
                stamp = self.get_clock().now().to_msg()
                self.track_pub.publish(pose_to_msg(T, self.p["base_frame"], stamp))
                self.est_pub.publish(pose_to_msg(self.logic.marker_pose(), self.p["base_frame"], stamp))
            return True

        def check_lost(self):
            if self.t_seen is not None and not self.lost and self.now() - self.t_seen > self.p["lost_timeout"]:
                self.lost = True
                self.n_lost += 1
                self.get_logger().warn(f"Marker {self.p['marker_id']} perso: il CLIK resta sull'ultimo obiettivo")

        def on_truth(self, msg):
            q = msg.pose.orientation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            self.truth = (msg.pose.position.x, msg.pose.position.y, yaw)

        def on_finished(self, msg):
            if msg.data:
                self.finish("il cartello si e' fermato (fine della traiettoria)")

        def finish(self, reason):
            """Chiude il CSV, scrive il riepilogo accanto ad esso e lo mostra nel log. Una sola volta."""
            if self.finished:
                return
            self.finished = True
            if self.csv is None:
                self.get_logger().info(f"Fine ({reason}): nessuna riga registrata, niente riepilogo")
                return
            t_end = self.now() - self.t0
            self.csv_file.close()
            extra = {"Rilevazioni ricevute / usate": f"{self.n_det} / {self.n_ok}",
                     "TF in ritardo (recuperate, perse)": f"{self.n_tf_wait} ({self.n_tf_late}, {self.n_tf_lost})",
                     "Marker persi": self.n_lost, "Rilevazioni scartate come salti": self.logic.rejected,
                     "Scarti Kalman (posizione / orientamento)": f"{self.logic.kf_rejected} / {self.logic.kf_ori_rejected}",
                     "Riagganci da zero": self.logic.resets, "Stime della normale": self.logic.acquisitions,
                     "File CSV": self.csv_path}
            text, _ = summarize(self.rows, self.t_move0, t_end, self.p["summary_skip"], extra)
            path = os.path.splitext(self.csv_path)[0] + "_riepilogo.txt"
            with open(path, "w", encoding="utf-8") as f:
                f.write(f"Inseguimento del marker {self.p['marker_id']} - fine: {reason}\n{text}\n")
            self.get_logger().info(f"Fine inseguimento: {reason}. Riepilogo in {path}\n{text}")

        def log_errors(self):
            """Riga del CSV: errore vero della camera e della stima, se la posa vera e' nota."""
            if self.finished or self.truth is None or not self.logic.ready():
                return
            try:
                T_cam = tf_to_T(self.tf_buffer.lookup_transform(
                    self.p["base_frame"], self.p["camera_frame"], Time()))
            except Exception:
                return
            if self.csv is None:
                d = os.path.expanduser(self.p["log_dir"])
                os.makedirs(d, exist_ok=True)
                path = os.path.join(d, f"tracking_{time.strftime('%Y%m%d_%H%M%S')}.csv")
                self.csv_file = open(path, "w", newline="")
                self.csv_path = path
                self.csv = csv.writer(self.csv_file)
                self.csv.writerow(["t_s", "visto", "cam_x", "cam_y", "cam_z",
                                   "err_pos_mm", "err_lat_mm", "err_dist_mm", "err_ang_deg",
                                   "err_stima_marker_mm", "true_x", "true_y", "true_yaw_deg"])
                self.t0 = self.now()
                self.get_logger().info(f"Valutazione: errori veri in {path}")
            x, y, yaw = self.truth
            e = tracking_errors(self.p, T_cam, x, y, yaw)
            c, _, _ = true_photo_pose(self.p, x, y, yaw)
            e_est = 1000 * float(np.linalg.norm(self.logic.marker_pose()[:3, 3] - c))
            tt = self.now() - self.t0
            if self.truth0 is None:
                self.truth0 = self.truth
            elif self.t_move0 is None and (math.hypot(x - self.truth0[0], y - self.truth0[1]) > 1e-3 or
                                           abs(yaw - self.truth0[2]) > math.radians(0.1)):
                self.t_move0 = tt
                self.get_logger().info(f"Il cartello si muove (t = {tt:.1f} s)")
            self.rows.append((tt, int(not self.lost), e["err_pos_mm"], e["err_lat_mm"], e["err_dist_mm"],
                              e["err_ang_deg"], e_est))
            self.csv.writerow([round(self.now() - self.t0, 3), int(not self.lost),
                               *[round(float(v), 4) for v in T_cam[:3, 3]],
                               round(e["err_pos_mm"], 2), round(e["err_lat_mm"], 2),
                               round(e["err_dist_mm"], 2), round(e["err_ang_deg"], 3),
                               round(e_est, 2), round(x, 4), round(y, 4), round(math.degrees(yaw), 2)])
            self.csv_file.flush()

    rclpy.init(args=args)
    node = MarkerTracker()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.finish("interrotto (Ctrl+C)")
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()