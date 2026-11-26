#!/usr/bin/env python3
"""Misura della distanza di arresto della catena CLIK + controller di posizione (Gazebo).

Cosa misura. Fa muovere la camera in linea retta da A a B con il CLIK (come fa l'ispezione) e, quando la camera ha
percorso una frazione f del tragitto, dà l'arresto nello stesso modo di `_safe_stop` dell'ispezione: pubblica su
/clik/target_pose la posa ATTUALE della camera. Registra la camera (TF base_link -> frame ottico) e /joint_states
finche' il braccio e' fermo. Ripete per piu' frazioni f, cioe' per velocita' diverse al momento dell'arresto.

Per ogni prova scrive: velocita' al comando, tempo morto (dal comando all'inizio della frenata), tempo di arresto,
distanza di arresto della camera (totale e lungo la direzione del moto) e lo scarto di ogni giunto.

Cosa NON misura: il ritardo del monitor dell'ispezione (tick a 20 Hz = fino a 50 ms, piu' l'eta' di /joint_states).
Lo si somma dopo: distanza = d_arresto + v * ritardo (lo script lo stampa).

Uso (nel mondo SENZA scatola, braccio nella posa iniziale o in una zona libera, simulazione avviata col CLIK):
    python3 prova_arresto.py --ros-args -p use_sim_time:=true
    python3 prova_arresto.py --dx 0.30 --fractions 0.15 0.3 0.5 0.7 0.9 --ros-args -p use_sim_time:=true
Senza ROS: python3 prova_arresto.py --selftest
"""
import argparse
import csv
import math
import sys

import numpy as np

# ---------------------------------------------------------------------------------------------------------
# analisi (senza ROS, provabile da sola)
# ---------------------------------------------------------------------------------------------------------


def speed_series(t, p, win=0.1):
    """Velocita' scalare [m/s] di ogni campione, per differenza su una finestra di `win` secondi."""
    t = np.asarray(t, float)
    p = np.asarray(p, float)
    v = np.zeros(len(t))
    j = 0
    for i in range(len(t)):
        while t[i] - t[j] > win:
            j += 1
        if t[i] - t[j] > 1e-6:
            v[i] = np.linalg.norm(p[i] - p[j]) / (t[i] - t[j])
    return v


def analyse_stop(t, p, q, t_cmd, direction, v_rest=0.002, t_rest=0.3, win=0.1):
    """t [s], p (N,3) posizione camera, q (N,6) giunti (o None), t_cmd = istante dell'arresto.
    Restituisce un dict con le metriche, o None se non si e' fermato."""
    t = np.asarray(t, float)
    p = np.asarray(p, float)
    v = speed_series(t, p, win)
    ic = int(np.searchsorted(t, t_cmd))
    ic = min(max(ic, 0), len(t) - 1)
    v_cmd = float(v[ic])
    # tempo morto: primo istante dopo il comando con velocita' sotto il 95 % di quella al comando
    after = np.arange(ic, len(t))
    below = [i for i in after if v[i] < 0.95 * v_cmd]
    t_dead = float(t[below[0]] - t[ic]) if below else float("nan")
    # punto di arresto = massimo avanzamento lungo il moto entro 1 s dal comando: dopo il picco il braccio
    # torna verso la posa di comando (il bersaglio e' dietro di lui), quindi "velocita' zero per 0.3 s" non c'e'
    u0 = np.asarray(direction, float)
    u0 = u0 / np.linalg.norm(u0)
    k1 = int(np.searchsorted(t, t_cmd + 1.0))
    seg = (p[ic:k1 + 1] - p[ic]) @ u0
    stop_i = ic + int(np.argmax(seg))
    d = p[stop_i] - p[ic]
    u = np.asarray(direction, float)
    u = u / np.linalg.norm(u)
    along = float(np.dot(d, u))
    out = {
        "v_cmd_mm_s": 1000 * v_cmd,
        "t_morto_s": t_dead,
        "t_arresto_s": float(t[stop_i] - t[ic]),
        "d_totale_mm": 1000 * float(np.linalg.norm(d)),
        "d_lungo_mm": 1000 * along,
        "d_laterale_mm": 1000 * float(np.linalg.norm(d - along * u)),
        "v_max_prova_mm_s": 1000 * float(np.max(v)),
    }
    if q is not None:
        q = np.asarray(q, float)
        # i giunti hanno il loro istante: si usa il campione piu' vicino
        out["dq_gradi"] = [float(math.degrees(x)) for x in (q[-1] - q[0])]
    return out


def synthetic_trial(f, d=0.30, vmax=0.15, w=4.0, delay=0.04, dt=0.005, seed=0):
    """Prova senza ROS: riferimento quintico verso B, arresto a progresso f, risposta del secondo ordine."""
    rng = np.random.default_rng(seed)
    T = max(1.0, 1.875 * d / vmax)
    t = np.arange(0, T + 6, dt)
    x = np.zeros(len(t))
    v = np.zeros(len(t))
    tgt = d
    t_cmd = None
    for i in range(1, len(t)):
        s = min(t[i] / T, 1.0)
        ref = d * (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5)
        vref = d * (30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4) / T if t[i] < T else 0.0
        if t_cmd is None and x[i - 1] >= f * d:
            t_cmd = t[i - 1]
        if t_cmd is not None and t[i] >= t_cmd + delay:      # il comando di arresto arriva dopo il ritardo
            ref, vref, tgt = x[i - 1], 0.0, x[i - 1]
        a = 2 * w * (vref - v[i - 1]) + w * w * (ref - x[i - 1])
        v[i] = v[i - 1] + a * dt
        x[i] = x[i - 1] + v[i] * dt
    p = np.stack([x, np.zeros_like(x), np.zeros_like(x)], axis=1) + rng.normal(0, 1e-5, (len(t), 3))
    return t, p, t_cmd


def selftest():
    print("Autotest con una risposta del secondo ordine (w = 4 rad/s, ritardo 40 ms):")
    ok = True
    for f in (0.2, 0.5, 0.8):
        t, p, t_cmd = synthetic_trial(f)
        r = analyse_stop(t, p, None, t_cmd, [1, 0, 0])
        if r is None:
            print("  f", f, "non fermo"); ok = False; continue
        print(f"  f={f}: v={r['v_cmd_mm_s']:.0f} mm/s  morto={r['t_morto_s']:.2f} s  arresto={r['t_arresto_s']:.2f} s  "
              f"d={r['d_totale_mm']:.1f} mm (lungo {r['d_lungo_mm']:.1f}, lat {r['d_laterale_mm']:.2f})")
        ok &= r["d_totale_mm"] > 1 and r["d_laterale_mm"] < 1
    print("OK" if ok else "ERRORE")
    return 0 if ok else 1


# ---------------------------------------------------------------------------------------------------------
# prova in Gazebo (ROS 2)
# ---------------------------------------------------------------------------------------------------------


def run_ros(args, ros_args):
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import JointState
    from tf2_ros import Buffer, TransformListener

    names = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
             "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]

    class StopTest(Node):
        def __init__(self):
            super().__init__("prova_arresto")
            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self)
            self.pub = self.create_publisher(PoseStamped, args.target_topic, 10)
            self.create_subscription(JointState, "/joint_states", self.on_joints, qos_profile_sensor_data)
            self.q_last = None
            self.tr_t, self.tr_p, self.tr_q = [], [], []        # traccia della prova in corso
            self.state = "wait_tf"
            self.trials = list(args.fractions) * args.repeat
            self.k = -1
            self.results = []
            self.rows_raw = []
            self.A = self.B = self.R = None
            self.t_state = 0.0
            self.t_cmd = None
            self.f = None
            self.create_timer(0.005, self.tick)

        def now(self):
            return self.get_clock().now().nanoseconds * 1e-9

        def on_joints(self, msg):
            try:
                self.q_last = np.array([msg.position[msg.name.index(n)] for n in names])
            except ValueError:
                pass

        def cam(self):
            try:
                tf = self.tf_buffer.lookup_transform(args.base_frame, args.camera_frame, Time())
            except Exception:
                return None
            s = tf.header.stamp.sec + tf.header.stamp.nanosec * 1e-9
            tr, r = tf.transform.translation, tf.transform.rotation
            return s, np.array([tr.x, tr.y, tr.z]), (r.x, r.y, r.z, r.w)

        def send(self, pos, quat):
            m = PoseStamped()
            m.header.stamp = self.get_clock().now().to_msg()
            m.header.frame_id = args.base_frame
            m.pose.position.x, m.pose.position.y, m.pose.position.z = map(float, pos)
            (m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w) = quat
            self.pub.publish(m)

        def log(self, s):
            self.get_logger().info(s)

        def rest(self, ref_t, ref_p):
            """True se la camera e' ferma (sotto 1 mm in 1 s) usando la traccia corrente."""
            n = len(self.tr_t)
            if n < 20 or self.tr_t[-1] - self.tr_t[0] < 1.0:
                return False
            t = np.array(self.tr_t)
            i = int(np.searchsorted(t, t[-1] - 1.0))
            return float(np.linalg.norm(np.array(self.tr_p[-1]) - np.array(self.tr_p[i]))) < 0.001

        def tick(self):
            c = self.cam()
            if c is None:
                return
            t, p, quat = c
            if self.tr_t and abs(t - self.tr_t[-1]) < 1e-9:      # stesso campione TF
                return
            self.tr_t.append(t)
            self.tr_p.append(p)
            self.tr_q.append(None if self.q_last is None else self.q_last.copy())
            now = self.now()

            if self.state == "wait_tf":
                self.R = quat
                self.A = p.copy()
                self.B = p + np.array([args.dx, args.dy, args.dz])
                self.dir = (self.B - self.A) / np.linalg.norm(self.B - self.A)
                self.log(f"A = {np.round(self.A, 3)}, B = {np.round(self.B, 3)}, {len(self.trials)} prove")
                self.next_trial()

            elif self.state == "to_A":
                if now - self.t_state > 2.0 and self.rest(t, p):
                    self.start_run()
                elif now - self.t_state > 30.0:
                    self.fail("la camera non e' tornata in A (posa irraggiungibile o CLIK non attivo?)")

            elif self.state == "run":
                prog = float(np.dot(p - self.A, self.dir)) / np.linalg.norm(self.B - self.A)
                if prog >= self.f:
                    self.t_cmd = t
                    self.p_cmd = p.copy()
                    self.send(p, quat)                      # = hold() dell'ispezione: bersaglio = posa attuale
                    self.t_cmd_wall = now
                    self.state = "braking"
                    self.t_state = now
                elif now - self.t_state > 20.0:
                    self.fail("la camera non si muove verso B: controlla --dx/--dy/--dz (portata, singolarita')")

            elif self.state == "braking":
                if now - self.t_state > 1.0 and self.rest(t, p) or now - self.t_state > 12.0:
                    self.finish_trial()

        def next_trial(self):
            self.k += 1
            if self.k >= len(self.trials):
                self.report()
                return
            self.f = self.trials[self.k]
            self.tr_t, self.tr_p, self.tr_q = [], [], []
            self.send(self.A, self.R)
            self.state = "to_A"
            self.t_state = self.now()
            self.log(f"prova {self.k + 1}/{len(self.trials)}: arresto a f = {self.f:.2f}")

        def start_run(self):
            self.tr_t, self.tr_p, self.tr_q = [], [], []
            self.send(self.B, self.R)
            self.state = "run"
            self.t_state = self.now()

        def finish_trial(self):
            t = np.array(self.tr_t)
            p = np.array(self.tr_p)
            qs = [x for x in self.tr_q]
            ic = int(np.searchsorted(t, self.t_cmd))
            q = None
            if all(x is not None for x in qs[ic:]):
                q = np.array(qs[ic:])
            r = analyse_stop(t, p, q, self.t_cmd, self.dir)
            if r is None:
                self.log(f"prova {self.k + 1}: il braccio non e' risultato fermo")
            else:
                r["f"] = self.f
                self.results.append(r)
                self.log(f"  v = {r['v_cmd_mm_s']:.0f} mm/s, tempo morto {r['t_morto_s']:.2f} s, arresto "
                         f"{r['t_arresto_s']:.2f} s, distanza {r['d_totale_mm']:.1f} mm")
            v = speed_series(t, p)
            for i in range(len(t)):
                self.rows_raw.append([self.k + 1, f"{t[i]:.4f}", f"{t[i] - self.t_cmd:.4f}",
                                      *[f"{x:.5f}" for x in p[i]], f"{1000 * v[i]:.2f}"])
            self.next_trial()

        def fail(self, msg):
            self.log("ERRORE: " + msg)
            self.state = "fail"
            self.report()

        def report(self):
            self.state = "done"
            keys = ["f", "v_cmd_mm_s", "t_morto_s", "t_arresto_s", "d_totale_mm", "d_lungo_mm", "d_laterale_mm",
                    "v_max_prova_mm_s"]
            with open(args.out, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(keys + [f"dq{j + 1}_gradi" for j in range(6)])
                for r in self.results:
                    w.writerow([f"{r[k]:.4f}" for k in keys] + [f"{x:.3f}" for x in r.get("dq_gradi", [])])
            with open(args.out.replace(".csv", "_tracce.csv"), "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["prova", "t", "t_da_comando", "x", "y", "z", "v_mm_s"])
                w.writerows(self.rows_raw)
            print("\nRisultati (distanza di arresto della camera dopo il comando):")
            print("   f   v [mm/s]  morto [s]  arresto [s]  d [mm]   lungo [mm]  lat [mm]")
            for r in self.results:
                print(f"{r['f']:5.2f} {r['v_cmd_mm_s']:9.0f} {r['t_morto_s']:10.2f} {r['t_arresto_s']:11.2f} "
                      f"{r['d_totale_mm']:8.1f} {r['d_lungo_mm']:11.1f} {r['d_laterale_mm']:9.2f}")
            if self.results:
                dm = max(r["d_totale_mm"] for r in self.results)
                vm = max(r["v_cmd_mm_s"] for r in self.results) / 1000.0
                print(f"\nMassimo: {dm:.1f} mm a {1000 * vm:.0f} mm/s.")
                print(f"Con il ritardo del monitor ({args.tick * 1000:.0f} ms di tick) la distanza sale a circa "
                      f"{dm + 1000 * vm * args.tick:.1f} mm (camera).")
                print("Il resto del braccio puo' muoversi di piu' della camera: guarda le colonne dq*_gradi.")
            print(f"\nFile: {args.out} e {args.out.replace('.csv', '_tracce.csv')}")
            rclpy.shutdown()

    rclpy.init(args=ros_args)
    node = StopTest()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception:
        # rclpy.shutdown() dentro report() fa terminare lo spin
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dx", type=float, default=0.30, help="spostamento A->B lungo x di base_link [m]")
    ap.add_argument("--dy", type=float, default=0.0)
    ap.add_argument("--dz", type=float, default=0.0)
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.15, 0.3, 0.5, 0.7, 0.9],
                    help="frazioni del tragitto alle quali dare l'arresto")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--tick", type=float, default=0.05, help="periodo del tick dell'ispezione [s]")
    ap.add_argument("--target-topic", default="/clik/target_pose")
    ap.add_argument("--base-frame", default="base_link")
    ap.add_argument("--camera-frame", default="zed_left_camera_frame_optical")
    ap.add_argument("--out", default="prova_arresto.csv")
    ap.add_argument("--selftest", action="store_true")
    args, ros_args = ap.parse_known_args()
    if args.selftest:
        sys.exit(selftest())
    run_ros(args, ros_args)


if __name__ == "__main__":
    main()