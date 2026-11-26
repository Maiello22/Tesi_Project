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

Ingressi : /aruco/markers (aruco_msgs/MarkerArray), TF, /marker_mover/true_pose (opzionale)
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
        self.est_v = np.zeros(3)            # velocita' stimata del marker (per l'anticipo)
        self.R_M_C = quat_to_mat(*p["standoff_quat"])
        self.phase = "aggancio"
        self.view_cmd = 0.0                 # [deg] direzione di vista comandata
        self.steps, self.step, self.t_step = [], 0, 0.0
        self.samples, self.step_samples = [], 0
        self.t_track = 0.0
        self.acquisitions = 0

    def ready(self):
        return self.pub_p is not None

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
    def on_detection(self, t, T_bm, T_cm, reliable=False):
        """reliable = posa STEREO (aruco_detector, confidence 1.0): normale precisa anche di
        fronte, quindi niente viste oblique e normale aggiornata in continuo (ori_tau_oblique)."""
        p = T_bm[:3, 3]
        q = mat_to_quat(T_bm[:3, :3])
        view = math.degrees(math.acos(max(-1.0, min(1.0, -float(T_cm[2, 2])))))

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
            self.log(f"Marker {self.p['marker_id']} agganciato: {np.round(self.est_p, 3)} "
                     f"(media di {len(self.init_p)} immagini)")
            if self.init_rel * 2 > len(self.init_p):     # pose stereo: la normale e' gia' buona
                self.log("Pose stereo: normale affidabile anche di fronte, nessuna vista obliqua")
                self._start_track(t)
            else:
                self._start_acquire(t, "avvio")
            return self.target()

        dt = max(1e-3, t - self.t_last) if t > self.t_last else 1e-3
        self.t_last = t

        # ---- scarto dei salti (rilevazioni sbagliate) ----
        if np.linalg.norm(p - self.est_p) > self.p["max_jump"] or \
                math.degrees(quat_angle(q, self.est_q)) > self.p["ori_outlier_deg"]:
            self.rejected += 1
            return self.target()

        # ---- posizione: passa-basso del primo ordine, alpha = 1 - exp(-dt / tau) ----
        a_p = 1.0 - math.exp(-dt / self.p["pos_tau"])
        old = self.est_p
        self.est_p = self.est_p + a_p * (p - self.est_p)

        # ---- velocita': derivata della stima filtrata, filtrata a sua volta (vel_tau) ----
        a_v = 1.0 - math.exp(-dt / self.p["vel_tau"])
        self.est_v = self.est_v + a_v * ((self.est_p - old) / dt - self.est_v)

        # ---- orientamento ----
        oblique = view >= self.p["min_view_angle_deg"]
        if reliable:                               # STEREO: aggiornamento continuo
            if self.phase != "stima":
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


# ===================================================================================
# Nodo ROS 2
# ===================================================================================

DEFAULTS = {
    "marker_id": 201,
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
    "gt_marker_offset": [-0.016, 0.0, 0.75],             # centro del marker nel frame del modello
    "log_dir": "~/ros2_ws/src/inspection_results",
    "log_rate": 15.0,                                    # [Hz] righe del CSV di valutazione
}


def main(args=None):
    import rclpy
    from aruco_msgs.msg import MarkerArray
    from geometry_msgs.msg import PoseStamped
    from rclpy.node import Node
    from rclpy.time import Time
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
            self.t_seen = None
            self.lost = False
            self.truth = None
            self.csv = None
            self.t0 = None
            self.create_timer(0.2, self.check_lost)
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
                q, pp = m.pose.pose.orientation, m.pose.pose.position
                vals = [q.x, q.y, q.z, q.w, pp.x, pp.y, pp.z]
                if not all(math.isfinite(v) for v in vals):
                    return
                frame = msg.header.frame_id or self.p["camera_frame"]
                try:     # posa della camera all'istante dell'immagine
                    T_bc = tf_to_T(self.tf_buffer.lookup_transform(
                        self.p["base_frame"], frame, Time.from_msg(msg.header.stamp)))
                except Exception:
                    return   # niente TF per quell'istante: meglio saltare che usare una posa sbagliata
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
                return

        def check_lost(self):
            if self.t_seen is not None and not self.lost and self.now() - self.t_seen > self.p["lost_timeout"]:
                self.lost = True
                self.get_logger().warn(f"Marker {self.p['marker_id']} perso: il CLIK resta sull'ultimo obiettivo")

        def on_truth(self, msg):
            q = msg.pose.orientation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            self.truth = (msg.pose.position.x, msg.pose.position.y, yaw)

        def log_errors(self):
            """Riga del CSV: errore vero della camera e della stima, se la posa vera e' nota."""
            if self.truth is None or not self.logic.ready():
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
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()