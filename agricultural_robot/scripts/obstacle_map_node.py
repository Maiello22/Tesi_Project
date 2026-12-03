#!/usr/bin/env python3
"""obstacle_map_node: nuvola di punti della ZED -> mappa degli ostacoli in base_link.

Sottoscrive una PointCloud2 (simulazione: /zed/depth/points dal bridge; ZED reale:
/zed/zed_node/point_cloud/cloud_registered, frame zed_left_camera_frame) e pubblica /obstacles/points
(PointCloud2 xyz float32 in base_link, centri di voxel) che inspection_node usa come ostacolo.

Per ogni nuvola:
  1. toglie i punti non validi e quelli fuori da [min_range, max_range] (distanza dalla camera);
  2. li porta in base_link con la TF all'istante della nuvola;
  3. tiene solo quota tra ground_z e max_z e distanza dall'asse della base < max_radius
     (il terreno e' gia' nel modello di collisione);
  4. downsample a voxel (lato `voxel`);
  5. AUTO-FILTRO: toglie i voxel entro self_margin dalle capsule del braccio e dai punti della camera
     (ur5e_collision.py, giunti da /joint_states): il robot non deve vedere se stesso come ostacolo;
  6. aggiorna la mappa persistente: un voxel e' pubblicato dopo `confirm_hits` osservazioni e sparisce
     dopo `map_ttl_s` secondi senza essere rivisto (0 = non sparisce mai).

LIMITE NOTO: un ostacolo che entra entro self_margin dal braccio senza essere stato visto prima viene
mascherato dall'auto-filtro. Il filtro agisce solo sui punti NUOVI: i voxel gia' in mappa restano.

TF: la nuvola e' portata in base_link con la TF al SUO istante; se non c'e' ancora aspetta in coda (al massimo
tf_wait_s) e poi viene scartata, senza ripiego sull'ultima TF (con la camera in moto darebbe punti falsi su suolo e oggetti).

Parametri (ROS): vedi DEFAULTS. Come aruco_detector, il log esce ogni `log_period_s` secondi di TEMPO DI
SIMULAZIONE (timer del nodo, use_sim_time) e riassume la finestra appena chiusa: nuvole ricevute, media
di punti/voxel per nuvola, voxel tolti come robot, tempo medio e massimo di elaborazione, e la mappa
(voxel e riquadro min/max in base_link: serve a verificare che un ostacolo noto cada dove deve).
"""
import math
import time

import numpy as np

try:
    from ur5e_collision import CollisionModel, link_capsules, _frames, _pts_seg_dist
except ImportError:   # modulo assente: nessun auto-filtro possibile -> il nodo rifiuta di partire
    CollisionModel = None

DEFAULTS = {
    "use_sim_time": True,
    "cloud_topic": "/zed/depth/points",      # reale: /zed/zed_node/point_cloud/cloud_registered
    "out_topic": "/obstacles/points",
    "base_frame": "base_link",
    "min_range": 0.30,           # [m] dalla camera (ZED 2i: ~0.3 m)
    "max_range": 3.0,            # [m] oltre, l'errore di profondita' cresce e il braccio non arriva
    "ground_z": 0.03,            # [m] sotto questa quota (base_link) i punti sono terreno
    "max_z": 2.0,
    "max_radius": 1.6,           # [m] dall'asse della base
    "voxel": 0.03,               # [m] deve coincidere con cloud_voxel di inspection_node
    "self_margin": 0.08,         # [m] oltre la superficie di capsule e camera: sotto, il punto e' il robot
    "confirm_hits": 2,           # nuvole consecutive-ish in cui un voxel deve comparire per essere pubblicato
    "map_ttl_s": 60.0,           # [s] 0 = mappa permanente (solo ostacoli statici)
    "max_voxels": 60000,
    "publish_rate": 2.0,         # [Hz] massimo; si pubblica solo dopo una nuvola nuova (vedi cloud_max_age_s)
    "tf_wait_s": 0.5,            # [s] una nuvola senza TF al suo istante aspetta in coda al massimo cosi'; poi e' scartata (nessun ripiego)
    "tf_retry_period_s": 0.02,   # [s] ogni quanto si riprovano le nuvole in coda
    "tf_queue_max": 5,           # nuvole in coda al massimo
    "log_period_s": 10.0,        # [s di simulazione] periodo del log riassuntivo (0 = nessun log periodico)
}


def _quat_to_R(x, y, z, w):
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def cloud_xyz(msg):
    """(N,3) float64 dai campi x,y,z (float32) di una PointCloud2, senza sensor_msgs_py."""
    offs = {f.name: f.offset for f in msg.fields}
    for k in ("x", "y", "z"):
        if k not in offs:
            raise ValueError("PointCloud2 senza campo " + k)
    n = msg.width * msg.height
    if n == 0:
        return np.zeros((0, 3))
    buf = np.frombuffer(msg.data, dtype=np.uint8).reshape(n, msg.point_step)
    cols = [buf[:, offs[k]:offs[k] + 4].copy().view("<f4").reshape(n) for k in ("x", "y", "z")]
    return np.stack(cols, axis=1).astype(np.float64)


class ObstacleMap:
    """Elaborazione pura (senza ROS): process(P_cam, R, t, q, now) aggiorna la mappa."""
    OFF = 1 << 20

    def __init__(self, p):
        self.p = dict(DEFAULTS)
        self.p.update(p)
        self.hits = {}          # codice voxel -> [ultima vista, numero di viste]
        self.cm = CollisionModel(margin=0.0) if CollisionModel is not None else None
        self.stats = {}

    # ---- voxel <-> codice intero ----
    def _code(self, V):
        K = V + self.OFF
        return (K[:, 0] << 42) | (K[:, 1] << 21) | K[:, 2]

    def _decode(self, codes):
        m = (1 << 21) - 1
        K = np.stack([(codes >> 42) & m, (codes >> 21) & m, codes & m], axis=1) - self.OFF
        return (K + 0.5) * self.p["voxel"]

    # ---- auto-filtro ----
    def self_mask(self, P, q):
        """True per i punti entro self_margin dal braccio o dalla camera."""
        m = np.zeros(len(P), bool)
        if len(P) == 0:
            return m
        caps, Ms = link_capsules(q)
        sm = self.p["self_margin"]
        for _n, p0, p1, r in caps:
            m |= _pts_seg_dist(P, p0, p1) - r < sm
        T6 = Ms[5]
        tool_w = (T6[:3, :3] @ self.cm.tool_pts.T).T + T6[:3, 3]
        from scipy.spatial import cKDTree
        d, _ = cKDTree(tool_w).query(P)
        m |= d < sm
        return m

    def process(self, Pc, R, t, q, now):
        p, st = self.p, {"in": len(Pc)}
        ok = np.isfinite(Pc).all(axis=1)
        r = np.linalg.norm(Pc, axis=1)
        ok &= (r >= p["min_range"]) & (r <= p["max_range"])
        P = Pc[ok]
        st["range"] = len(P)
        P = P @ R.T + t
        ok = (P[:, 2] > p["ground_z"]) & (P[:, 2] < p["max_z"]) & (np.hypot(P[:, 0], P[:, 1]) < p["max_radius"])
        P = P[ok]
        st["zone"] = len(P)
        if len(P):
            V = np.floor(P / p["voxel"]).astype(np.int64)
            codes = np.unique(self._code(V))
            C = self._decode(codes)
        else:
            codes, C = np.zeros(0, np.int64), np.zeros((0, 3))
        st["voxel"] = len(codes)
        if len(C):
            own = self.self_mask(C, q)
            codes, C = codes[~own], C[~own]
        st["self"] = st["voxel"] - len(codes)
        for c in codes.tolist():
            e = self.hits.get(c)
            if e is None:
                self.hits[c] = [now, 1]
            else:
                e[0] = now
                e[1] += 1
        if p["map_ttl_s"] > 0:
            old = [c for c, e in self.hits.items() if now - e[0] > p["map_ttl_s"]]
            for c in old:
                del self.hits[c]
        if len(self.hits) > p["max_voxels"]:      # si tengono i piu' recenti
            keep = sorted(self.hits.items(), key=lambda kv: -kv[1][0])[:p["max_voxels"]]
            self.hits = dict(keep)
        self.stats = st
        return st

    def points(self):
        """Voxel confermati (N,3) in base_link."""
        codes = np.array([c for c, e in self.hits.items() if e[1] >= self.p["confirm_hits"]], np.int64)
        return self._decode(codes) if len(codes) else np.zeros((0, 3))


def main(args=None):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import JointState, PointCloud2, PointField
    from tf2_ros import Buffer, TransformListener

    class ObstacleMapNode(Node):
        def __init__(self):
            super().__init__("obstacle_map_node")
            p = {k: self.declare_parameter(k, v).value for k, v in DEFAULTS.items() if k != "use_sim_time"}
            if CollisionModel is None:
                raise RuntimeError("ur5e_collision.py non trovato accanto a obstacle_map_node.py: "
                                   "senza auto-filtro il robot vedrebbe se stesso come ostacolo")
            self.map = ObstacleMap(p)
            self.p = self.map.p
            self.q = None
            self.last_pub = -1e9
            self._reset_window()
            self.pending = []
            self.last_err = ""
            self.n_notf = self.n_noq = 0          # totali dall'avvio, mostrati solo se non nulli
            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self, spin_thread=True)   # TF aggiornata in un thread suo
            self.create_subscription(JointState, "/joint_states", self.on_joints, qos_profile_sensor_data)
            self.create_subscription(PointCloud2, self.p["cloud_topic"], self.on_cloud, qos_profile_sensor_data)
            self.pub = self.create_publisher(PointCloud2, self.p["out_topic"], 1)
            self.create_timer(self.p["tf_retry_period_s"], self.retry_pending)
            if self.p["log_period_s"] > 0:
                self.create_timer(self.p["log_period_s"], self.log_window)    # tempo di simulazione
            self.get_logger().info(f"obstacle_map_node: {self.p['cloud_topic']} -> {self.p['out_topic']}, "
                                   f"voxel {self.p['voxel']} m, auto-filtro {self.p['self_margin']} m, "
                                   f"log ogni {self.p['log_period_s']:g} s")

        def _reset_window(self):
            self.w_n = 0
            self.w_notf = 0
            self.w_late = 0
            self.w_in = self.w_zone = self.w_vox = self.w_self = 0
            self.w_ms = []

        def on_joints(self, msg):
            names = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
                     "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
            try:
                self.q = np.array([msg.position[msg.name.index(n)] for n in names])
            except ValueError:
                pass

        def on_cloud(self, msg):
            if self.q is None:      # senza i giunti non si puo' togliere il robot dalla nuvola
                self.n_noq += 1
                return
            if not self._try_cloud(msg):
                # la TF all'istante della nuvola non c'e' ancora (di solito il suo istante e' appena oltre l'ultima TF
                # ricevuta): la nuvola aspetta in coda e si riprova ogni tf_retry_period_s, al massimo tf_wait_s.
                # NESSUN ripiego sull'ultima TF: con la camera in moto darebbe punti falsi su suolo e oggetti.
                self.pending.append(msg)
                while len(self.pending) > self.p["tf_queue_max"]:
                    self.pending.pop(0)
                    self.w_notf += 1
                    self.n_notf += 1

        def retry_pending(self):
            if not self.pending:
                return
            now = self.get_clock().now()
            keep = []
            for msg in self.pending:
                if self._try_cloud(msg):
                    self.w_late += 1
                elif (now - Time.from_msg(msg.header.stamp)).nanoseconds * 1e-9 > self.p["tf_wait_s"]:
                    self.w_notf += 1
                    self.n_notf += 1
                else:
                    keep.append(msg)
            self.pending = keep

        def _try_cloud(self, msg):
            """True se la nuvola e' stata elaborata (TF all'istante disponibile)."""
            try:
                tf = self.tf_buffer.lookup_transform(self.p["base_frame"], msg.header.frame_id, msg.header.stamp)
            except Exception as e:
                self.last_err = str(e).replace("\n", " ")[:110]
                return False
            tr, ro = tf.transform.translation, tf.transform.rotation
            R, t = _quat_to_R(ro.x, ro.y, ro.z, ro.w), np.array([tr.x, tr.y, tr.z])
            now = self.get_clock().now().nanoseconds * 1e-9
            t0 = time.perf_counter()
            st = self.map.process(cloud_xyz(msg), R, t, self.q, now)
            self.w_ms.append(1000.0 * (time.perf_counter() - t0))
            self.w_n += 1
            self.w_in += st.get("in", 0)
            self.w_zone += st.get("zone", 0)
            self.w_vox += st.get("voxel", 0)
            self.w_self += st.get("self", 0)
            if now - self.last_pub >= 1.0 / self.p["publish_rate"]:
                self.last_pub = now
                self.publish(self.map.points())
            return True

        def publish(self, P):
            m = PointCloud2()
            m.header.frame_id = self.p["base_frame"]
            m.header.stamp = self.get_clock().now().to_msg()
            m.height, m.width = 1, len(P)
            m.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                        for i, n in enumerate("xyz")]
            m.is_bigendian, m.point_step, m.row_step = False, 12, 12 * len(P)
            m.is_dense = True
            m.data = P.astype(np.float32).tobytes()
            self.pub.publish(m)

        def log_window(self):
            """Una riga per finestra di log_period_s secondi simulati, poi i contatori ripartono."""
            P = self.map.points()
            box = ("vuota" if len(P) == 0 else
                   f"x[{P[:, 0].min():.2f},{P[:, 0].max():.2f}] y[{P[:, 1].min():.2f},{P[:, 1].max():.2f}] "
                   f"z[{P[:, 2].min():.2f},{P[:, 2].max():.2f}]")
            n = self.w_n
            warn = ""
            if self.w_late:
                warn += f" | elaborate dopo attesa della TF: {self.w_late}"
            if self.w_notf:
                warn += f" | scartate per TF mancante all'istante: {self.w_notf} ({self.last_err})"
            if self.n_noq:
                warn += f" | scartate per giunti mancanti (da avvio): {self.n_noq}"
            if n:
                ms = np.array(self.w_ms)
                self.get_logger().info(
                    f"Ultimi {self.p['log_period_s']:g} s: {n} nuvole, per nuvola in media {self.w_in // n} punti, "
                    f"{self.w_zone // n} in zona, {self.w_vox // n} voxel, {self.w_self // n} tolti come robot | "
                    f"elaborazione {ms.mean():.0f} ms in media, {ms.max():.0f} ms al massimo | "
                    f"mappa {len(P)} voxel {box}{warn}")
            else:
                self.get_logger().info(f"Ultimi {self.p['log_period_s']:g} s: nessuna nuvola elaborata | "
                                       f"mappa {len(P)} voxel {box}{warn}")
            self._reset_window()

    rclpy.init(args=args)
    node = ObstacleMapNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()