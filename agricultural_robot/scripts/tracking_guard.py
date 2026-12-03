#!/usr/bin/env python3
"""
tracking_guard: controllo di sicurezza tra marker_tracker e clik_node (inseguimento).

    marker_tracker --> /tracker/target --> tracking_guard --> /clik/track_pose --> clik_node
                                                 ^
                                           /joint_states

Per ogni obiettivo del tracker (posa della camera in base_link) controlla, con le stesse funzioni
dell'ispezione (ur5e_select.select_config e ur5e_collision.CollisionModel):

  - raggiungibilita' (soluzione IK), limiti di giunto, manipolabilita' >= w_min (singolarita');
  - collisioni: braccio con se' stesso, camera + supporto con i link, suolo (posa e percorso in giunti);
  - stesso RAMO della configurazione attuale (gomito, polso, spalla): un cambio di ramo e' rifiutato.

Obiettivo valido: inoltrato a /clik/track_pose. Non valido: NON si inoltra, il CLIK resta sull'ultimo
obiettivo valido e il nodo scrive la causa nel log.

SALTI. Il CLIK segue il riferimento in linea retta nello spazio cartesiano: con un salto grande
(marker riapparso lontano, obiettivi rifiutati per un po') il percorso reale puo' passare da pose che
nessuno ha verificato. Se il nuovo obiettivo dista piu' di step_pos [m] o step_ang_deg [gradi] dall'ultimo
inoltrato, ci si arriva a TAPPE di al piu' quella lunghezza lungo il segmento, ognuna controllata, e la
tappa successiva parte solo quando la camera e' arrivata (waypoint_tol) a quella precedente.

MONITOR. A ogni ciclo, con i giunti MISURATI, si calcola lo spazio libero: sotto stop_margin [m] il nodo
ferma il braccio (pubblica la posa attuale della camera su /clik/target_pose, come lo stop dell'ispezione)
e non inoltra altro finche' lo spazio libero non torna sopra stop_margin + stop_hyst.

Non considera ostacoli esterni (nuvola di punti): solo il robot e il suolo.

Ingressi : /tracker/target (PoseStamped, base_link), /joint_states
Uscite   : /clik/track_pose (PoseStamped), /clik/target_pose (solo per lo stop)
"""
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ur5e_select as U                                              # noqa: E402
from ur5e_collision import CollisionModel, boxes_from_list                            # noqa: E402
from marker_tracker import make_T, mat_to_quat, quat_to_mat, slerp   # noqa: E402

DEFAULTS = {
    "input_topic": "/tracker/target",
    "output_topic": "/clik/track_pose",
    "stop_topic": "/clik/target_pose",
    "joint_states_topic": "/joint_states",
    "base_frame": "base_link",
    "joint_names": ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
                    "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"],
    "rate": 20.0,                # [Hz] ciclo del nodo (il calcolo si fa solo se serve)
    "margin": 0.02,              # [m] distanza minima da suolo e link (come l'ispezione)
    "ground_z": 0.0,             # [m] quota del suolo in base_link (0 = piano della base; robot su un tavolo alto 0.73 m: -0.73)
    "obstacle_boxes": [-1.0],    # ostacoli statici, 7 valori per scatola: x y z sx sy sz yaw_deg in base_link; [-1] = nessuno
    "w_min": 0.03,               # soglia di manipolabilita' (quella del DLS del CLIK)
    "require_same_branch": True,
    "path_steps": 10,            # campioni del controllo di manipolabilita' sul percorso in giunti
    "path_collision_steps": 6,   # campioni del controllo di collisione sul percorso in giunti
    "step_pos": 0.05,            # [m] salto massimo tra due obiettivi inoltrati di seguito
    "step_ang_deg": 15.0,        # [deg] idem per l'orientamento
    "waypoint_tol": 0.03,        # [m] la tappa successiva parte quando la camera e' a tanto dalla precedente
    "waypoint_tol_deg": 10.0,    # [deg] idem per l'orientamento
    "stop_margin": 0.010,        # [m] spazio libero misurato sotto il quale si ferma il braccio
    "stop_hyst": 0.010,          # [m] isteresi per ripartire
    "joint_timeout": 0.5,        # [s] /joint_states piu' vecchi: non si inoltra nulla
    "report_period": 5.0,        # [s] riepilogo nel log
}


def rot_angle(Ra, Rb):
    """Angolo [rad] della rotazione relativa tra due matrici di rotazione."""
    c = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return math.acos(max(-1.0, min(1.0, float(c))))


def toward(T_from, T_to, max_pos, max_ang):
    """Posa a distanza al piu' max_pos [m] / max_ang [rad] da T_from, sul segmento verso T_to."""
    dp = T_to[:3, 3] - T_from[:3, 3]
    d = float(np.linalg.norm(dp))
    ang = rot_angle(T_from[:3, :3], T_to[:3, :3])
    f = max(d / max_pos, ang / max_ang)
    if f <= 1.0:
        return T_to.copy()
    frac = 1.0 / f
    q = slerp(mat_to_quat(T_from[:3, :3]), mat_to_quat(T_to[:3, :3]), frac)
    return make_T(quat_to_mat(*q), T_from[:3, 3] + frac * dp)


class Result:
    """kind: forward | reject | wait | stop | hold | idle."""

    def __init__(self, kind, T=None, cause="", jump=False, w=None):
        self.kind, self.T, self.cause, self.jump, self.w = kind, T, cause, jump, w


class GuardLogic:
    """Logica del guard, senza ROS. step(target, q) -> Result."""

    def __init__(self, p, collision=None, log=print):
        self.p = p
        self.log = log
        self.cm = collision if collision is not None else CollisionModel(
            margin=p["margin"], boxes=boxes_from_list(p.get("obstacle_boxes")), ground_z=p.get("ground_z", 0.0))
        self.prm = U.Params(collision=self.cm, z_min=p.get("ground_z", 0.0), w_min=p["w_min"], path_steps=p["path_steps"],
                            path_collision_steps=p["path_collision_steps"])
        self.T_fwd = None          # ultimo obiettivo inoltrato (riferimento da cui si limitano i salti)
        self.stopped = False
        self.busy = False          # True: serve un altro ciclo anche senza nuovi obiettivi (salto in corso)
        self.counts = {"inoltrati": 0, "tappe": 0, "stop": 0}
        self.rejects = {}

    def _reject(self, cause):
        self.rejects[cause] = self.rejects.get(cause, 0) + 1
        return Result("reject", cause=cause)

    def step(self, target, q):
        p = self.p
        q = np.asarray(q, float)
        T_cam = U.fk_cam(q)

        # ---- monitor: spazio libero con i giunti misurati ----
        clear, who = self.cm.min_clearance(q, detail=True)
        if clear < p["stop_margin"]:
            self.busy = False
            if not self.stopped:
                self.stopped = True
                self.T_fwd = T_cam
                self.counts["stop"] += 1
                return Result("stop", T_cam, cause=f"spazio libero {1000 * clear:.0f} mm ({who})")
            return Result("hold", cause="fermo: spazio libero insufficiente")
        if self.stopped:
            if clear < p["stop_margin"] + p["stop_hyst"]:
                return Result("hold", cause="fermo: attendo spazio libero")
            self.stopped = False
            self.log(f"Spazio libero {1000 * clear:.0f} mm: riprendo")

        if target is None:
            self.busy = False
            return Result("idle")
        if self.T_fwd is None:
            self.T_fwd = T_cam

        # ---- salti: a tappe, ognuna dopo l'arrivo della precedente ----
        max_ang = math.radians(p["step_ang_deg"])
        d = float(np.linalg.norm(target[:3, 3] - self.T_fwd[:3, 3]))
        a = rot_angle(self.T_fwd[:3, :3], target[:3, :3])
        jump = d > p["step_pos"] or a > max_ang
        if jump:
            self.busy = True
            near = (float(np.linalg.norm(T_cam[:3, 3] - self.T_fwd[:3, 3])) <= p["waypoint_tol"] and
                    rot_angle(T_cam[:3, :3], self.T_fwd[:3, :3]) <= math.radians(p["waypoint_tol_deg"]))
            if not near:
                return Result("wait", cause="attendo l'arrivo alla tappa precedente")
            cand = toward(self.T_fwd, target, p["step_pos"], max_ang)
        else:
            self.busy = False
            cand = target

        # ---- controlli: IK, limiti, singolarita', collisioni, ramo ----
        sel = U.select_config(cand, q, self.prm)
        if sel.status != "ok":
            return self._reject(sel.status)
        if p["require_same_branch"] and sel.branch != U.branch(q):
            return self._reject("cambio di ramo")
        self.T_fwd = cand
        self.counts["inoltrati"] += 1
        if jump:
            self.counts["tappe"] += 1
        return Result("forward", cand, jump=jump, w=sel.w)


# ===================================================================================
# Nodo ROS 2
# ===================================================================================

def main(args=None):
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from rclpy.node import Node
    from sensor_msgs.msg import JointState

    def msg_to_T(msg):
        q, p = msg.pose.orientation, msg.pose.position
        return make_T(quat_to_mat(q.x, q.y, q.z, q.w), [p.x, p.y, p.z])

    def T_to_msg(T, frame, stamp):
        m = PoseStamped()
        m.header.stamp, m.header.frame_id = stamp, frame
        m.pose.position.x, m.pose.position.y, m.pose.position.z = map(float, T[:3, 3])
        q = mat_to_quat(T[:3, :3])
        (m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z,
         m.pose.orientation.w) = map(float, q)
        return m

    class TrackingGuard(Node):
        def __init__(self):
            super().__init__("tracking_guard")
            self.p = {k: self.declare_parameter(k, v).value for k, v in DEFAULTS.items()}
            self.logic = GuardLogic(self.p, log=self.get_logger().info)
            self.target = None
            self.new = False
            self.q = None
            self.t_q = None
            self.pub = self.create_publisher(PoseStamped, self.p["output_topic"], 1)
            self.pub_stop = self.create_publisher(PoseStamped, self.p["stop_topic"], 1)
            self.create_subscription(PoseStamped, self.p["input_topic"], self.on_target, 1)
            self.create_subscription(JointState, self.p["joint_states_topic"], self.on_joints, 10)
            self.create_timer(1.0 / self.p["rate"], self.tick)
            self.t_report = time.monotonic()
            self.get_logger().info(
                f"tracking_guard: {self.p['input_topic']} -> {self.p['output_topic']}, margine {self.p['margin']:.2f} m, "
                f"w_min {self.p['w_min']:.2f}, tappe {self.p['step_pos'] * 100:.0f} cm / {self.p['step_ang_deg']:.0f} gradi")

        def now(self):
            return self.get_clock().now().nanoseconds * 1e-9

        def on_target(self, msg):
            if msg.header.frame_id and msg.header.frame_id != self.p["base_frame"]:
                self.get_logger().warn(f"Obiettivo in {msg.header.frame_id}, atteso {self.p['base_frame']}: ignorato",
                                       throttle_duration_sec=5.0)
                return
            self.target = msg_to_T(msg)
            self.new = True

        def on_joints(self, msg):
            pos = dict(zip(msg.name, msg.position))
            try:
                self.q = np.array([pos[n] for n in self.p["joint_names"]], float)
            except KeyError:
                return
            self.t_q = self.now()

        def tick(self):
            if self.q is None or self.now() - self.t_q > self.p["joint_timeout"]:
                if self.new:
                    self.get_logger().warn("Giunti misurati assenti o vecchi: non inoltro", throttle_duration_sec=2.0)
                return
            lg = self.logic
            if not (self.new or lg.busy or lg.stopped):
                self._report()
                return
            self.new = False
            res = lg.step(self.target, self.q)
            stamp = self.get_clock().now().to_msg()
            if res.kind == "forward":
                self.pub.publish(T_to_msg(res.T, self.p["base_frame"], stamp))
            elif res.kind == "stop":
                self.pub_stop.publish(T_to_msg(res.T, self.p["base_frame"], stamp))
                self.get_logger().error(f"STOP: {res.cause}")
            elif res.kind == "reject":
                self.get_logger().warn(f"Obiettivo rifiutato: {res.cause}. Il CLIK resta sull'ultimo valido",
                                       throttle_duration_sec=2.0)
            self._report()

        def _report(self):
            if time.monotonic() - self.t_report < self.p["report_period"]:
                return
            self.t_report = time.monotonic()
            lg = self.logic
            if lg.counts["inoltrati"] or lg.rejects or lg.counts["stop"]:
                self.get_logger().info(f"inoltrati {lg.counts['inoltrati']} (di cui tappe {lg.counts['tappe']}), "
                                       f"rifiutati {lg.rejects or 0}, stop {lg.counts['stop']}")

    rclpy.init(args=args)
    node = TrackingGuard()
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