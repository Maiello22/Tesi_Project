#!/usr/bin/env python3
"""
aruco_detector: rilevamento di marker ArUco multipli e stima della loro posa 6D (agricultural_robot).

Sottoscrive:
  image_topic        (sensor_msgs/Image)       immagine della camera sinistra ZED
  camera_info_topic  (sensor_msgs/CameraInfo)  intrinseci (K, D) e frame ottico
  (con stereo: true anche l'immagine e la camera_info DESTRA, e la TF tra le due ottiche)

Pubblica:
  /aruco/markers      (aruco_msgs/MarkerArray)  posa di ogni marker nel frame ottico SINISTRO
  /aruco/debug_image  (sensor_msgs/Image)       immagine con contorni, ID, assi e modo (mono/stereo)
  TF <frame ottico> -> aruco_<id>               una trasformata per ogni marker

COME VIENE STIMATA LA POSA (marker per marker)
  Passo 1, SEMPRE: solvePnP con IPPE_SQUARE sulla sola camera sinistra (MONO).
    Vista frontale la normale ha un errore di 6-8 gradi (ambiguita' IPPE: la deformazione
    prospettica e' quasi nulla). In stereo IPPE serve comunque: e' il primo filtro (se
    restituisce NaN o fallisce, il marker viene scartato PRIMA di provare lo stereo).
  Passo 2, solo con stereo: true e se il marker e' visto anche a destra nella coppia dello stesso
    istante: gli angoli vengono triangolati, la posa iniziale si ottiene con un
    allineamento rigido (Kabsch) e si raffina con Levenberg-Marquardt minimizzando l'errore
    di riproiezione nelle DUE immagini (stereo_pose.py). La profondita' degli angoli e'
    misurata dalla disparita': la normale e' precisa anche di fronte (~0.1-0.4 gradi a 0.30 m).
    Se la posa stereo e' valida SOSTITUISCE quella mono; altrimenti resta quella mono.
    La stima stereo e' accettata solo se: errore di riproiezione rms <= stereo_max_reproj_px,
    tutti i lati triangolati entro stereo_max_side_err dal lato vero, z > 0, R finita.
    Se la coppia sincronizzata manca da 0.5 s si lavora in solo-mono sull'immagine sinistra.

  RICERCA A DESTRA (stereo_roi: true, default). Il marker a destra non si cerca su tutta
    l'immagine: la posa MONO del passo 1 predice dove cadono i 4 angoli nell'immagine destra
    (estrinseci della TF + intrinseci destri) e il rilevamento gira solo su una finestra attorno
    a quella predizione (margine: stereo_roi_margin_frac del lato in pixel + stereo_roi_margin_px,
    molto piu' dell'errore della posa mono). Gli angoli trovati sono poi gli stessi del rilevamento
    a tutta immagine (il raffinamento subpixel lavora sui pixel, non sulla finestra). Se nella
    finestra il marker non si trova e stereo_roi_fallback: true, si ripiega sul rilevamento a
    tutta immagine (una volta per frame). stereo_roi: false = comportamento originale.

Il messaggio e' lo stesso nei due casi (frame ottico sinistro); Marker.confidence vale 1.0
per una posa STEREO e 0.5 per una posa MONO (i nodi a valle lo usano per fidarsi di piu' dello stereo).

PRESTAZIONI: ogni 10 s il nodo scrive una riga con frame al secondo (di parete e di tempo
simulato), fattore di tempo reale, quanto resta occupato il callback e i millisecondi medi per
fase (conv, det_l, det_r, pnp, stereo, out). Se "occupato" e' vicino al 100% il collo di bottiglia
e' il detector; se e' basso, i frame arrivano gia' radi dalla simulazione.

Dettagli della simulazione: marker ID 201, DICT_ARUCO_ORIGINAL, lato 0.12 m (il quadrato NERO,
bordo escluso: se in Gazebo la dimensione fosse diversa le distanze sarebbero in scala).
Funziona sia con OpenCV 4.5 (Ubuntu 22.04 / Humble) sia con le versioni recenti (>= 4.7).
"""

import math
import os
import sys
import time
from collections import defaultdict

import cv2
import numpy as np
import rclpy
from aruco_msgs.msg import Marker, MarkerArray
from cv_bridge import CvBridge
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformBroadcaster, TransformListener

# stereo_pose.py sta nella stessa cartella dello script: lo si aggiunge al path cosi' l'import
# funziona sia da `ros2 run` (installato) sia lanciando il file a mano
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stereo_pose import stereo_marker_pose  # noqa: E402


def rotation_matrix_to_quaternion(R):
    """Converte una matrice di rotazione 3x3 in quaternione (x, y, z, w).
    Metodo di Shepperd: sceglie il ramo con il denominatore piu' grande per non dividere per
    numeri vicini a zero (stabile per qualsiasi rotazione)."""
    trace = R[0, 0] + R[1, 1] + R[2, 2]
    if trace > 0.0:  # w e' la componente dominante
        s = 0.5 / math.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:  # x dominante
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:  # y dominante
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:  # z dominante
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return x, y, z, w


class PerfStats:
    """Accumula i tempi per fase [ms] e gli istanti dei frame; serve solo al log di prestazioni."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = defaultdict(float)
        self.cnt = defaultdict(int)
        self.max = defaultdict(float)
        self.n_frames = 0
        self.n_pair = 0       # frame elaborati con la coppia sinistra+destra
        self.n_single = 0     # frame elaborati con la sola sinistra
        self.roi_ok = 0       # marker trovati nella finestra a destra
        self.roi_miss = 0     # finestra senza marker (poi eventuale ripiego a tutta immagine)
        self.stamp_first = None
        self.stamp_last = None
        self.wall_first = None
        self.wall_last = None

    def add(self, stage, ms):
        self.sum[stage] += ms
        self.cnt[stage] += 1
        if ms > self.max[stage]:
            self.max[stage] = ms

    def frame(self, stamp_s, wall_s, pair):
        self.n_frames += 1
        if pair:
            self.n_pair += 1
        else:
            self.n_single += 1
        if self.stamp_first is None:
            self.stamp_first, self.wall_first = stamp_s, wall_s
        self.stamp_last, self.wall_last = stamp_s, wall_s

    def mean(self, stage):
        return self.sum[stage] / self.cnt[stage] if self.cnt[stage] else 0.0

    def summary(self, wall_window):
        """Testo per il log: frame/s, RTF, occupazione del callback, ms medi per fase."""
        if self.n_frames == 0:
            return None
        span_w = (self.wall_last - self.wall_first) if self.n_frames > 1 else 0.0
        span_s = (self.stamp_last - self.stamp_first) if self.n_frames > 1 else 0.0
        rate_w = (self.n_frames - 1) / span_w if span_w > 0 else float("nan")
        rate_s = (self.n_frames - 1) / span_s if span_s > 0 else float("nan")
        rtf = span_s / span_w if span_w > 0 else float("nan")
        busy = 100.0 * self.sum["tot"] / (1000.0 * wall_window) if wall_window > 0 else float("nan")
        parts = []
        for st in ("conv", "det_l", "det_r", "pnp", "stereo", "out"):
            if self.cnt[st]:
                parts.append(f"{st} {self.mean(st):.1f}")
        roi = ""
        if self.roi_ok + self.roi_miss:
            roi = f", finestra dx trovata {100.0 * self.roi_ok / (self.roi_ok + self.roi_miss):.0f}%"
        return (f"Prestazioni ultimi {wall_window:.0f} s: {self.n_frames} frame "
                f"({rate_w:.1f}/s parete, {rate_s:.1f}/s sim, RTF {rtf:.2f}; "
                f"{self.n_pair} coppie, {self.n_single} sinistre sole); "
                f"callback occupato {busy:.0f}%; ms medi: " + ", ".join(parts) +
                f", tot {self.mean('tot'):.1f} (max {self.max['tot']:.0f}){roi}")


class ArucoDetector(Node):

    def __init__(self):
        super().__init__("aruco_detector")

        # ---------------- Parametri ----------------
        # (i valori di default sono quelli del codice; a runtime comanda aruco_detector.yaml)
        self.declare_parameter("image_topic", "/zed/left/image")
        self.declare_parameter("camera_info_topic", "/zed/left/camera_info")
        self.declare_parameter("dictionary", "DICT_ARUCO_ORIGINAL")
        self.declare_parameter("marker_size", 0.12)  # lato del quadrato nero [m]
        self.declare_parameter("marker_ids", [-1])  # [-1] = accetta tutti gli ID
        self.declare_parameter("publish_tf", True)
        self.declare_parameter("publish_debug_image", True)
        self.declare_parameter("tf_prefix", "aruco_")
        # stereo (camera destra della ZED)
        self.declare_parameter("stereo", True)
        self.declare_parameter("right_image_topic", "/zed/right/image")
        self.declare_parameter("right_camera_info_topic", "/zed/right/camera_info")
        self.declare_parameter("stereo_max_dt", 0.005)  # [s] scarto massimo tra gli stamp
        self.declare_parameter("stereo_max_reproj_px", 2.0)  # oltre: stima stereo scartata
        self.declare_parameter("stereo_max_side_err", 0.01)  # [m] errore sul lato triangolato
        # ricerca a destra solo in una finestra predetta dalla posa mono
        self.declare_parameter("stereo_roi", True)  # false = rilevamento a tutta immagine
        self.declare_parameter("stereo_roi_margin_frac", 0.4)  # margine: frazione del lato [px]
        self.declare_parameter("stereo_roi_margin_px", 12.0)  # margine minimo [px]
        self.declare_parameter("stereo_roi_fallback", True)  # finestra vuota -> tutta immagine

        image_topic = self.get_parameter("image_topic").value
        info_topic = self.get_parameter("camera_info_topic").value
        dict_name = self.get_parameter("dictionary").value
        self.marker_size = float(self.get_parameter("marker_size").value)
        ids = list(self.get_parameter("marker_ids").value)
        # None = nessun filtro sugli ID; altrimenti insieme degli ID accettati
        self.allowed_ids = None if (len(ids) == 0 or -1 in ids) else set(int(i) for i in ids)
        self.publish_tf = bool(self.get_parameter("publish_tf").value)
        self.publish_debug = bool(self.get_parameter("publish_debug_image").value)
        self.tf_prefix = self.get_parameter("tf_prefix").value
        self.stereo = bool(self.get_parameter("stereo").value)
        self.max_dt = float(self.get_parameter("stereo_max_dt").value)
        self.max_reproj = float(self.get_parameter("stereo_max_reproj_px").value)
        self.max_side_err = float(self.get_parameter("stereo_max_side_err").value)
        self.use_roi = bool(self.get_parameter("stereo_roi").value)
        self.roi_margin_frac = float(self.get_parameter("stereo_roi_margin_frac").value)
        self.roi_margin_px = float(self.get_parameter("stereo_roi_margin_px").value)
        self.roi_fallback = bool(self.get_parameter("stereo_roi_fallback").value)

        # ---------------- Detector ArUco ----------------
        if not hasattr(cv2.aruco, dict_name):
            raise ValueError(f"Dizionario ArUco sconosciuto: {dict_name}")
        dict_id = getattr(cv2.aruco, dict_name)

        # L'API di cv2.aruco e' cambiata in OpenCV 4.7: si supportano entrambe, e in tutti e due i
        # casi si attiva il raffinamento SUBPIXEL degli angoli (da cui dipende la precisione della posa)
        if hasattr(cv2.aruco, "ArucoDetector"):  # OpenCV >= 4.7
            self.dictionary = cv2.aruco.getPredefinedDictionary(dict_id)
            params = cv2.aruco.DetectorParameters()
            params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
            self.detector = cv2.aruco.ArucoDetector(self.dictionary, params)
            self._detect = lambda gray: self.detector.detectMarkers(gray)
        else:  # OpenCV 4.5 (Humble)
            self.dictionary = cv2.aruco.Dictionary_get(dict_id)
            params = cv2.aruco.DetectorParameters_create()
            params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
            self._detect = lambda gray: cv2.aruco.detectMarkers(
                gray, self.dictionary, parameters=params)

        # Punti 3D degli angoli nel frame del marker (ordine richiesto da IPPE_SQUARE):
        # alto-sx, alto-dx, basso-dx, basso-sx. Z esce dalla faccia del marker.
        # (lo stesso ordine e' quello degli angoli restituiti da detectMarkers, e lo stereo
        # confronta gli angoli di sinistra e destra con l'ordine identico)
        h = self.marker_size / 2.0
        self.obj_points = np.array(
            [[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]], dtype=np.float32)
        self.obj_points64 = self.obj_points.astype(np.float64)

        # ---------------- Stato camera ----------------
        self.K = None
        self.D = None
        self.camera_frame = None
        self.seen_ids = set()  # per il messaggio "nuovo marker" (una volta per ID)
        self.K_r = None  # camera destra
        self.D_r = None
        self.R_rl = None  # estrinseci: X_destra = R_rl X_sinistra + t_rl (dalla TF)
        self.t_rl = None
        self.t_last_pair = -1.0  # istante (orologio del nodo) dell'ultima coppia stereo usata
        self.n_stereo = 0  # contatori delle pose dell'ultima finestra di 10 s (report_stats)
        self.n_mono = 0
        self.perf = PerfStats()
        self.perf_t0 = time.perf_counter()

        # ---------------- ROS I/O ----------------
        self.bridge = CvBridge()
        self.tf_broadcaster = TransformBroadcaster(self)
        self.markers_pub = self.create_publisher(MarkerArray, "/aruco/markers", 10)
        self.debug_pub = self.create_publisher(Image, "/aruco/debug_image", 1)

        self.create_subscription(CameraInfo, info_topic, self.camera_info_cb, 10)
        # immagine sinistra da sola: usata in MONO, e in STEREO quando la coppia non arriva
        self.create_subscription(Image, image_topic, self.image_cb, qos_profile_sensor_data)

        if self.stereo:
            import message_filters
            # la TF serve a leggere UNA volta gli estrinseci sinistra->destra (giunti fissi)
            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self)
            self.create_subscription(CameraInfo, self.get_parameter("right_camera_info_topic").value,
                                     self.right_info_cb, 10)
            sub_l = message_filters.Subscriber(self, Image, image_topic, qos_profile=qos_profile_sensor_data)
            sub_r = message_filters.Subscriber(self, Image, self.get_parameter("right_image_topic").value,
                                               qos_profile=qos_profile_sensor_data)
            # accoppia le immagini con stamp entro max_dt (0.005 s, molto meno del periodo a 15 Hz)
            self.sync = message_filters.ApproximateTimeSynchronizer([sub_l, sub_r], 5, self.max_dt)
            self.sync.registerCallback(self.pair_cb)
        self.create_timer(10.0, self.report_stats)

        self.get_logger().info(
            f"ArUco detector: {dict_name}, lato {self.marker_size:.3f} m, "
            f"immagine '{image_topic}', camera_info '{info_topic}', "
            + ("STEREO con '" + self.get_parameter("right_image_topic").value + "'"
               + (" (finestra dx)" if self.use_roi else " (dx a tutta immagine)")
               if self.stereo else "MONO"))

    # ------------------------------------------------------------------
    def camera_info_cb(self, msg: CameraInfo):
        """Intrinseci della camera sinistra (K 3x3, distorsione D) e nome del frame ottico."""
        if self.K is None:
            self.get_logger().info(f"camera_info ricevuta (frame '{msg.header.frame_id}')")
        self.K = np.array(msg.k, dtype=np.float64).reshape(3, 3)
        self.D = np.array(msg.d, dtype=np.float64) if len(msg.d) > 0 else np.zeros(5)
        self.camera_frame = msg.header.frame_id

    def right_info_cb(self, msg: CameraInfo):
        """Intrinseci della camera destra."""
        if self.K_r is None:
            self.get_logger().info(f"camera_info destra ricevuta (frame '{msg.header.frame_id}')")
        self.K_r = np.array(msg.k, dtype=np.float64).reshape(3, 3)
        self.D_r = np.array(msg.d, dtype=np.float64) if len(msg.d) > 0 else np.zeros(5)

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def report_stats(self):
        """Ogni 10 s: pose stereo/mono (lo stereo regge?) e prestazioni del detector."""
        tot = self.n_stereo + self.n_mono
        if tot:
            self.get_logger().info(f"Pose degli ultimi 10 s: {self.n_stereo} stereo, {self.n_mono} mono")
        self.n_stereo = self.n_mono = 0
        t1 = time.perf_counter()
        text = self.perf.summary(t1 - self.perf_t0)
        if text:
            self.get_logger().info(text)
        self.perf.reset()
        self.perf_t0 = t1

    def _extrinsics(self, left_frame, right_frame):
        """X_destra = R_rl X_sinistra + t_rl, dalla TF (giunti fissi dell'URDF: si legge una volta)."""
        if self.R_rl is not None:
            return True
        try:
            tf = self.tf_buffer.lookup_transform(right_frame, left_frame, Time())
        except Exception:
            self.get_logger().warn(f"Stereo: TF {left_frame} -> {right_frame} non ancora disponibile",
                                   throttle_duration_sec=5.0)
            return False
        # quaternione -> matrice di rotazione (formula standard)
        q, p = tf.transform.rotation, tf.transform.translation
        x, y, z, w = q.x, q.y, q.z, q.w
        self.R_rl = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        self.t_rl = np.array([p.x, p.y, p.z])
        self.get_logger().info(f"Stereo: base {np.linalg.norm(self.t_rl):.4f} m "
                               f"(t = {np.round(self.t_rl, 4)}, {left_frame} -> {right_frame})")
        return True

    # ------------------------------------------------------------------
    def image_cb(self, msg: Image):
        """Immagine sinistra da sola: in STEREO si usa solo se la coppia non arriva da 0.5 s."""
        if self.stereo and self._now() - self.t_last_pair < 0.5:
            return  # la coppia sincronizzata sta arrivando: la elabora pair_cb (evita il doppio lavoro)
        self.process(msg, None)

    def pair_cb(self, msg_l: Image, msg_r: Image):
        """Coppia sinistra/destra sincronizzata: elaborazione completa con lo stereo."""
        self.t_last_pair = self._now()
        self.process(msg_l, msg_r)

    def _stereo_pose(self, img_points, right, marker_id):
        """Posa stereo del marker (R, t, rms) o None se non disponibile / non coerente."""
        if right is None or marker_id not in right:
            return None  # il marker non e' visto a destra (o manca la coppia)
        res = stereo_marker_pose(self.obj_points, img_points, right[marker_id],
                                 self.K, self.D, self.K_r, self.D_r, self.R_rl, self.t_rl)
        if res is None:
            return None
        R, t, rms, X = res
        # controlli di coerenza: lati del quadrato triangolato (4 distanze tra angoli consecutivi)
        # devono essere pari al lato vero entro max_side_err; riproiezione sotto soglia
        sides = np.linalg.norm(X - np.roll(X, -1, axis=0), axis=1)
        if rms > self.max_reproj or np.max(np.abs(sides - self.marker_size)) > self.max_side_err \
                or t[2] <= 0.0 or not np.all(np.isfinite(R)):
            self.get_logger().warn(f"Stereo scartato per id {marker_id}: riproiezione {rms:.2f} px, "
                                   f"lati {np.round(sides, 4)} m", throttle_duration_sec=2.0)
            return None
        return R, t, rms

    # ---- immagini ----
    def _gray(self, msg, want_color=False):
        """(frame BGR o None, immagine in grigio). Senza debug si chiede subito mono8 a cv_bridge
        (una sola conversione); con l'immagine di debug serve anche il frame a colori."""
        if want_color:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            return frame, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return None, self.bridge.imgmsg_to_cv2(msg, desired_encoding="mono8")

    def _detect_full_right(self, gray_r):
        """Angoli di tutti i marker dell'immagine destra: {id: (4, 2)} (stesso ordine della sinistra)."""
        corners_r, ids_r, _ = self._detect(gray_r)
        if ids_r is None:
            return {}
        return {int(i): c.reshape(4, 2).astype(np.float64) for c, i in zip(corners_r, ids_r.flatten())}

    def _predict_right_corners(self, R, t):
        """Angoli del marker nell'immagine destra, predetti dalla posa (mono) nel frame ottico
        sinistro con gli estrinseci della TF. None se un angolo cade dietro la camera destra."""
        X = (R @ self.obj_points64.T).T + np.asarray(t, dtype=np.float64).reshape(1, 3)
        Xr = (self.R_rl @ X.T).T + self.t_rl
        if np.any(Xr[:, 2] <= 1e-3):
            return None
        p, _ = cv2.projectPoints(Xr, np.zeros(3), np.zeros(3), self.K_r, self.D_r)
        return p.reshape(4, 2)

    def _right_corners_roi(self, gray_r, marker_id, R, t):
        """Angoli del marker a destra cercandolo solo in una finestra attorno alla predizione.
        None se la predizione non e' utilizzabile o nella finestra il marker non c'e'."""
        pred = self._predict_right_corners(R, t)
        if pred is None or not np.all(np.isfinite(pred)):
            return None
        h, w = gray_r.shape[:2]
        x0, y0 = pred.min(axis=0)
        x1, y1 = pred.max(axis=0)
        pad = max(self.roi_margin_px, self.roi_margin_frac * max(x1 - x0, y1 - y0))
        xa, ya = int(max(0, math.floor(x0 - pad))), int(max(0, math.floor(y0 - pad)))
        xb, yb = int(min(w, math.ceil(x1 + pad))), int(min(h, math.ceil(y1 + pad)))
        if xb - xa < 24 or yb - ya < 24:  # finestra fuori dall'immagine o degenere
            return None
        corners, ids, _ = self._detect(np.ascontiguousarray(gray_r[ya:yb, xa:xb]))
        if ids is None:
            return None
        for c, i in zip(corners, ids.flatten()):
            if int(i) == marker_id:
                return c.reshape(4, 2).astype(np.float64) + np.array([xa, ya], dtype=np.float64)
        return None

    def process(self, msg: Image, msg_r):
        """Rilevamento + posa + pubblicazione. msg_r e' None in modalita' solo-mono."""
        if self.K is None:
            self.get_logger().warn("In attesa di camera_info...", throttle_duration_sec=5.0)
            return

        pf = time.perf_counter
        t_start = t = pf()
        stamp_s = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.perf.frame(stamp_s, t_start, msg_r is not None)

        frame, gray = self._gray(msg, want_color=self.publish_debug)
        t = self._lap("conv", t)
        corners, ids, _ = self._detect(gray)
        t = self._lap("det_l", t)

        # Ricerca a destra: si prepara solo se serve (coppia presente, almeno un marker a sinistra,
        # intrinseci destri ricevuti ed estrinseci disponibili).
        #  - stereo_roi: false -> si rileva a tutta immagine subito (comportamento originale)
        #  - stereo_roi: true  -> si converte soltanto; ogni marker si cerca nella sua finestra,
        #    dopo aver ottenuto la sua posa mono (che serve a predire dove cade a destra)
        right = None  # {id: angoli} del rilevamento a tutta immagine (se fatto)
        gray_r = None
        stereo_ok = (msg_r is not None and ids is not None and self.K_r is not None and
                     self._extrinsics(msg.header.frame_id or self.camera_frame, msg_r.header.frame_id))
        if stereo_ok:
            _, gray_r = self._gray(msg_r)
            t = self._lap("conv", t)
            if not self.use_roi:
                right = self._detect_full_right(gray_r)
                t = self._lap("det_r", t)

        frame_id = msg.header.frame_id or self.camera_frame
        out = MarkerArray()
        out.header.stamp = msg.header.stamp  # lo stamp e' quello dell'immagine, non "adesso"
        out.header.frame_id = frame_id
        transforms = []
        out_ms = 0.0  # tempo della fase "out" (messaggi, TF, disegno, pubblicazione) in questo frame

        if ids is not None:
            for marker_corners, marker_id in zip(corners, ids.flatten()):
                marker_id = int(marker_id)
                if self.allowed_ids is not None and marker_id not in self.allowed_ids:
                    continue

                # PASSO 1 (sempre): posa MONO con IPPE_SQUARE
                t = pf()
                img_points = marker_corners.reshape(4, 2).astype(np.float32)
                ok, rvec, tvec = cv2.solvePnP(
                    self.obj_points, img_points, self.K, self.D,
                    flags=cv2.SOLVEPNP_IPPE_SQUARE)
                # solvePnP puo' restituire NaN con un marker visto di taglio o tagliato dal bordo
                # dell'immagine: la posa si scarta (una TF con NaN viene rifiutata da tf2 e
                # avvelenerebbe le medie dell'ispezione)
                # NB: questo scarto avviene PRIMA dello stereo: un marker con IPPE non valido
                # non arriva mai al passo 2 (limite noto)
                if not ok or not (np.all(np.isfinite(rvec)) and np.all(np.isfinite(tvec))):
                    continue

                R, _ = cv2.Rodrigues(rvec)
                t_vec = tvec.flatten()
                t = self._lap("pnp", t)

                # ricerca del marker a destra (solo con stereo_roi: finestra predetta dalla posa mono)
                if stereo_ok and self.use_roi:
                    c_r = self._right_corners_roi(gray_r, marker_id, R, t_vec)
                    if c_r is not None:
                        self.perf.roi_ok += 1
                    else:
                        self.perf.roi_miss += 1
                        if self.roi_fallback:  # una sola volta per frame, poi si riusa
                            if right is None:
                                right = self._detect_full_right(gray_r)
                            c_r = right.get(marker_id)
                    right_marker = {marker_id: c_r} if c_r is not None else {}
                    t = self._lap("det_r", t)
                else:
                    right_marker = right

                # PASSO 2 (se possibile): posa STEREO, che sostituisce la mono
                t = pf()
                st = self._stereo_pose(img_points, right_marker, marker_id)
                if right_marker is not None and marker_id in right_marker:
                    t = self._lap("stereo", t)  # solo se lo stereo e' stato davvero tentato
                if st is not None:  # posa STEREO: sostituisce quella MONO
                    R, t_vec = st[0], st[1]
                    rvec, _ = cv2.Rodrigues(R)  # rvec/tvec servono anche al disegno degli assi
                    tvec = t_vec.reshape(3, 1)
                    self.n_stereo += 1
                else:
                    self.n_mono += 1
                t = pf()  # da qui: costruzione dei messaggi e disegno (fase "out")
                qx, qy, qz, qw = rotation_matrix_to_quaternion(R)
                if not np.all(np.isfinite([qx, qy, qz, qw])) or t_vec[2] <= 0.0:
                    continue  # quaternione non valido o marker "dietro" la camera

                if marker_id not in self.seen_ids:
                    self.seen_ids.add(marker_id)
                    self.get_logger().info(
                        f"Nuovo marker: {self.tf_prefix}{marker_id} a {float(np.linalg.norm(t_vec)):.2f} m "
                        f"(padre '{frame_id}', {'stereo' if st is not None else 'mono'})")

                m = Marker()
                m.header = out.header
                m.id = marker_id
                m.pose.pose.position.x = float(t_vec[0])
                m.pose.pose.position.y = float(t_vec[1])
                m.pose.pose.position.z = float(t_vec[2])
                m.pose.pose.orientation.x = qx
                m.pose.pose.orientation.y = qy
                m.pose.pose.orientation.z = qz
                m.pose.pose.orientation.w = qw
                m.confidence = 1.0 if st is not None else 0.5  # 1.0 stereo, 0.5 mono
                out.markers.append(m)

                if self.publish_tf:
                    tf = TransformStamped()
                    tf.header = out.header
                    tf.child_frame_id = f"{self.tf_prefix}{marker_id}"
                    tf.transform.translation.x = float(t_vec[0])
                    tf.transform.translation.y = float(t_vec[1])
                    tf.transform.translation.z = float(t_vec[2])
                    tf.transform.rotation.x = qx
                    tf.transform.rotation.y = qy
                    tf.transform.rotation.z = qz
                    tf.transform.rotation.w = qw
                    transforms.append(tf)

                if self.publish_debug:
                    # assi del marker sull'immagine di debug (rosso X, verde Y, blu Z)
                    if hasattr(cv2, "drawFrameAxes"):
                        cv2.drawFrameAxes(frame, self.K, self.D, rvec, tvec, self.marker_size * 0.5)
                    else:  # OpenCV piu' vecchi
                        cv2.aruco.drawAxis(frame, self.K, self.D, rvec, tvec, self.marker_size * 0.5)
                    # errore di riproiezione rms sulla camera sinistra (con la posa finale, mono o stereo)
                    proj, _ = cv2.projectPoints(self.obj_points, rvec, tvec, self.K, self.D)
                    reproj = float(np.sqrt(np.mean(np.sum(
                        (proj.reshape(4, 2) - img_points) ** 2, axis=1))))
                    c = img_points[0]
                    mode = "stereo" if st is not None else "mono"
                    cv2.putText(frame, f"id {marker_id} {mode} z={t_vec[2]:.3f} m err={reproj:.2f} px",
                                (int(c[0]), int(c[1]) - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
                out_ms += (pf() - t) * 1e3

        t = pf()
        if self.publish_debug:
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)

        # si pubblica sempre (anche vuoto): chi sta a valle capisce cosi' che il marker non c'e' piu'
        self.markers_pub.publish(out)
        if transforms:
            self.tf_broadcaster.sendTransform(transforms)

        if self.publish_debug:
            debug_msg = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
            debug_msg.header = msg.header
            self.debug_pub.publish(debug_msg)
        t_end = pf()
        self.perf.add("out", out_ms + (t_end - t) * 1e3)
        self.perf.add("tot", (t_end - t_start) * 1e3)

    def _lap(self, stage, t0):
        """Registra il tempo [ms] da t0 per la fase `stage` e restituisce l'istante attuale."""
        t1 = time.perf_counter()
        self.perf.add(stage, (t1 - t0) * 1e3)
        return t1


def main(args=None):
    rclpy.init(args=args)
    node = ArucoDetector()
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