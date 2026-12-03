#!/usr/bin/env python3
"""
tracking_start: porta la camera davanti al marker per poter iniziare l'inseguimento.

Il tracker parte solo se la camera vede il marker. Dalla posa iniziale del robot la camera puo' guardare da
un'altra parte (guarda dalla parte opposta al cartello) e il percorso rettilineo nello spazio
cartesiano fino al cartello passa sopra la base, dove non c'e' soluzione IK. Questo nodo sceglie la
configurazione con ur5e_select.select_config (limiti, singolarita', collisioni, ramo) e porta la camera li'
con tappe di al piu' step_deg gradi nei giunti, controllate una per una, mandate al CLIK su /clik/target_pose
(punto-punto) come fa l'ispezione. Una tappa parte quando la camera e' arrivata alla precedente.

Uso (simulazione e CLIK avviati, mondo tracking.sdf):
    ros2 run agricultural_robot tracking_start.py --ros-args -p use_sim_time:=true
Poi, a camera ferma e marker visibile (ros2 topic echo /aruco/markers --once):
    ros2 launch agricultural_robot tracking.launch.py

La posa di arrivo di default e' quella davanti al cartello 202 di tracking.sdf, a 0.30 m e perpendicolare:
camera in (0, 0.684, 0.65) che guarda verso +Y (z = altezza del centro del marker: 0.50 per 201 e 204,
0.65 per 202, 0.90 per 203). Per un altro mondo: -p x:=.. -p y:=.. -p z:=.. -p qx:=.. ecc.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ur5e_select as U                                      # noqa: E402
from ur5e_collision import CollisionModel, boxes_from_list    # noqa: E402
from marker_tracker import make_T, quat_to_mat               # noqa: E402

DEFAULTS = {
    "x": 0.0, "y": 0.684, "z": 0.65,                          # camera davanti al cartello 202 di tracking.sdf
    "qx": -0.7071068, "qy": 0.0, "qz": 0.0, "qw": 0.7071068,  # asse ottico verso +Y
    "step_deg": 15.0,         # [gradi] tappa massima nei giunti
    "wp_tol": 0.03,           # [m] tappa intermedia raggiunta
    "wp_tol_deg": 10.0,
    "final_tol": 0.01,        # [m] posa finale raggiunta
    "final_tol_deg": 3.0,
    "wp_timeout": 25.0,       # [s] per tappa
    "margin": 0.02,
    "ground_z": 0.0,          # [m] quota del suolo in base_link (robot su un tavolo di 0.73 m: -0.73)
    "obstacle_boxes": [-1.0],  # x y z sx sy sz yaw_deg in base_link, 7 valori per scatola; [-1] = nessuno
    "joint_names": ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
                    "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"],
}


def plan(q, T_goal, step_deg=15.0, margin=0.02, ground_z=0.0, boxes=None):
    """Pose intermedie (4x4, base_link) da q alla posa T_goal della camera. Restituisce (lista, stato)."""
    cm = CollisionModel(margin=margin, boxes=boxes, ground_z=ground_z)
    sel = U.select_config(T_goal, q, U.Params(collision=cm, use_rrt=True, z_min=ground_z))
    if sel.status != "ok":
        return None, sel.status
    return U.joint_waypoints_path(q, sel.path, step_deg), "ok"


def pose_error(Ta, Tb):
    c = (np.trace(Ta[:3, :3].T @ Tb[:3, :3]) - 1.0) / 2.0
    return float(np.linalg.norm(Ta[:3, 3] - Tb[:3, 3])), math.degrees(math.acos(max(-1.0, min(1.0, float(c)))))


def main(args=None):
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from rclpy.node import Node
    from sensor_msgs.msg import JointState

    class Start(Node):
        def __init__(self):
            super().__init__("tracking_start")
            self.p = {k: self.declare_parameter(k, v).value for k, v in DEFAULTS.items()}
            self.pub = self.create_publisher(PoseStamped, "/clik/target_pose", 1)
            self.create_subscription(JointState, "/joint_states", self.on_joints, 10)
            self.q = None
            self.wps = None
            self.i = 0
            self.sent_at = None
            self.done = False
            self.create_timer(0.1, self.tick)

        def now(self):
            return self.get_clock().now().nanoseconds * 1e-9

        def on_joints(self, msg):
            pos = dict(zip(msg.name, msg.position))
            try:
                self.q = np.array([pos[n] for n in self.p["joint_names"]], float)
            except KeyError:
                pass

        def send(self, T):
            from marker_tracker import mat_to_quat
            m = PoseStamped()
            m.header.stamp = self.get_clock().now().to_msg()
            m.header.frame_id = "base_link"
            m.pose.position.x, m.pose.position.y, m.pose.position.z = map(float, T[:3, 3])
            (m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z,
             m.pose.orientation.w) = map(float, mat_to_quat(T[:3, :3]))
            self.pub.publish(m)
            self.sent_at = self.now()

        def tick(self):
            if self.done or self.q is None:
                return
            if self.wps is None:
                p = self.p
                T_goal = make_T(quat_to_mat(p["qx"], p["qy"], p["qz"], p["qw"]), [p["x"], p["y"], p["z"]])
                self.wps, status = plan(self.q, T_goal, p["step_deg"], p["margin"],
                                        p["ground_z"], boxes_from_list(p["obstacle_boxes"]))
                if self.wps is None:
                    self.get_logger().error(f"Posa non raggiungibile in sicurezza: {status}")
                    self.done = True
                    return
                self.get_logger().info(f"Percorso pianificato: {len(self.wps)} tappe da {p['step_deg']:.0f} gradi")
                self.send(self.wps[0])
                return
            T_now = U.fk_cam(self.q)
            last = self.i == len(self.wps) - 1
            tol, tol_a = ((self.p["final_tol"], self.p["final_tol_deg"]) if last
                          else (self.p["wp_tol"], self.p["wp_tol_deg"]))
            d, a = pose_error(T_now, self.wps[self.i])
            if d <= tol and a <= tol_a:
                if last:
                    self.get_logger().info("Camera in posizione davanti al marker: avvia il tracking")
                    self.done = True
                    return
                self.i += 1
                self.send(self.wps[self.i])
            elif self.now() - self.sent_at > self.p["wp_timeout"]:
                self.get_logger().error(f"Tappa {self.i + 1}/{len(self.wps)} non raggiunta in "
                                        f"{self.p['wp_timeout']:.0f} s (scarto {1000 * d:.0f} mm, {a:.1f} gradi)")
                self.done = True

    rclpy.init(args=args)
    node = Start()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()