#!/usr/bin/env python3
"""
marker_mover: muove un cartello ArUco in Gazebo lungo una traiettoria NOTA (mese 3).

Serve a valutare l'inseguimento: la posa vera del cartello e' nota istante per istante e viene
pubblicata su /marker_mover/true_pose, cosi' marker_tracker puo' scrivere l'errore vero della
camera (CSV in inspection_results).

Traiettoria (nel mondo, attorno alla posa iniziale x0, y0, yaw0 del modello):
  - spostamento LATERALE (nel piano del cartello)    : amp_lat   * sin(2 pi f t)
  - spostamento in PROFONDITA' (lungo la normale)    : amp_depth * sin(2 pi f t + pi/2)
      (con entrambe le ampiezze il centro percorre un'ellisse)
  - rotazione attorno alla verticale (yaw)           : amp_yaw   * sin(2 pi f_yaw t)
  Le ampiezze crescono dolcemente da 0 al valore pieno in ramp_time (niente gradino iniziale);
  prima ci sono hold_time secondi fermi (il tracker aggancia il marker), dopo duration secondi
  il cartello torna nella posa iniziale e il nodo si ferma.

Il moto si comanda con il servizio di Gazebo /world/<world>/set_pose (ignition.msgs.Pose)
attraverso il comando `ign service` (Fortress non ha le librerie python di ignition-transport).
Un processo alla volta: la frequenza reale e' quella che il comando riesce a tenere (~10-20 Hz),
e la posa pubblicata come "vera" e' sempre quella effettivamente inviata.

Ipotesi: base_link del robot coincide con l'origine del mondo (come nella valutazione dell'ispezione).
"""

import math
import subprocess

DEFAULTS = {
    "world": "inspection",
    "model": "aruco_tag_202",
    "x0": 0.0, "y0": 1.0, "z0": 0.0, "yaw0": 1.5708,   # posa iniziale (come in multi_marker.sdf)
    "amp_lat": 0.10,       # [m]
    "amp_depth": 0.0,      # [m]
    "freq": 0.05,          # [Hz] periodo 20 s: velocita' di picco 2 pi f A = 3.1 cm/s con A = 10 cm
    "amp_yaw_deg": 0.0,    # [deg]
    "freq_yaw": 0.03,      # [Hz]
    "hold_time": 5.0,      # [s] fermo all'inizio
    "ramp_time": 5.0,      # [s] crescita delle ampiezze
    "duration": 60.0,      # [s] durata del moto (dopo hold_time)
    "rate": 20.0,          # [Hz] frequenza massima dei comandi
    "true_pose_topic": "/marker_mover/true_pose",
    "finished_topic": "/marker_mover/finished",    # std_msgs/Bool True a fine traiettoria
}


def trajectory(p, t):
    """Posa del modello (x, y, z, yaw) al tempo t [s] dall'avvio."""
    tm = t - p["hold_time"]
    if tm <= 0.0 or tm >= p["duration"]:
        return p["x0"], p["y0"], p["z0"], p["yaw0"]
    s = min(1.0, tm / p["ramp_time"]) if p["ramp_time"] > 0 else 1.0
    s = s * s * (3 - 2 * s)                                   # rampa dolce (smoothstep)
    w = 2 * math.pi * p["freq"]
    lat = s * p["amp_lat"] * math.sin(w * tm)
    dep = s * p["amp_depth"] * math.sin(w * tm + math.pi / 2) - s * p["amp_depth"]   # parte da 0
    yaw = p["yaw0"] + s * math.radians(p["amp_yaw_deg"]) * math.sin(2 * math.pi * p["freq_yaw"] * tm)
    c, si = math.cos(p["yaw0"]), math.sin(p["yaw0"])
    # assi del modello: X = -normale del cartello (la faccia guarda -X), Y = laterale
    x = p["x0"] + lat * (-si) + dep * (-c)
    y = p["y0"] + lat * c + dep * (-si)
    return x, y, p["z0"], yaw


class GzSetPose:
    """Chiamata asincrona a /world/<world>/set_pose: al massimo una richiesta in corso."""

    def __init__(self, world, log):
        self.service = f"/world/{world}/set_pose"
        self.proc = None
        self.sent = None          # posa dell'ultima richiesta ancora da confermare
        log(f"set_pose tramite 'ign service -s {self.service}'")

    def busy(self):
        return self.proc is not None and self.proc.poll() is None

    def send(self, name, x, y, z, yaw):
        qz, qw = math.sin(yaw / 2), math.cos(yaw / 2)
        if self.busy():
            return False
        req = (f'name: "{name}", position: {{x: {x:.5f}, y: {y:.5f}, z: {z:.5f}}}, '
               f'orientation: {{x: 0, y: 0, z: {qz:.6f}, w: {qw:.6f}}}')
        self.proc = subprocess.Popen(
            ["ign", "service", "-s", self.service, "--reqtype", "ignition.msgs.Pose",
             "--reptype", "ignition.msgs.Boolean", "--timeout", "300", "--req", req],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.sent = (x, y, z, yaw)
        return True

    def completed(self):
        """Posa (x, y, z, yaw) dell'ultima richiesta appena conclusa con successo, altrimenti None.
        Il cartello si e' spostato davvero solo da qui: la posa vera si pubblica adesso, non quando
        parte la chiamata (che dura circa 0,4 s e falserebbe l'errore misurato)."""
        if self.sent is None or self.busy():
            return None
        pose, self.sent = self.sent, None
        return pose if self.proc.returncode == 0 else None


def main(args=None):
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from std_msgs.msg import Bool

    class MarkerMover(Node):
        def __init__(self):
            super().__init__("marker_mover")
            self.p = {k: self.declare_parameter(k, v).value for k, v in DEFAULTS.items()}
            for k, v in self.p.items():          # i numeri passati come interi da riga di comando
                if isinstance(DEFAULTS[k], float):
                    self.p[k] = float(v)
            self.gz = GzSetPose(self.p["world"], self.get_logger().info)
            self.pub = self.create_publisher(PoseStamped, self.p["true_pose_topic"], 10)
            # fine del moto: marker_tracker chiude il CSV e scrive il riepilogo (transient_local: arriva anche se tardi)
            self.fin_pub = self.create_publisher(
                Bool, self.p["finished_topic"],
                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                           reliability=ReliabilityPolicy.RELIABLE))
            self.announced = False
            self.t0 = None
            self.done = False
            self.create_timer(1.0 / self.p["rate"], self.tick)
            w = 2 * math.pi * self.p["freq"]
            self.get_logger().info(
                f"marker_mover: {self.p['model']} laterale {100 * self.p['amp_lat']:.0f} cm, profondita' "
                f"{100 * self.p['amp_depth']:.0f} cm, yaw {self.p['amp_yaw_deg']:.0f} deg, f {self.p['freq']} Hz "
                f"(v picco {100 * w * math.hypot(self.p['amp_lat'], self.p['amp_depth']):.1f} cm/s); "
                f"fermo {self.p['hold_time']:.0f} s, moto {self.p['duration']:.0f} s")

        def tick(self):
            now = self.get_clock().now()
            if self.t0 is None:
                if now.nanoseconds == 0:      # sim time non ancora arrivato
                    return
                self.t0 = now
            t = (now - self.t0).nanoseconds * 1e-9
            # posa vera: si pubblica quando la chiamata precedente e' conclusa (il cartello e' li')
            done = self.gz.completed()
            if done is not None:
                x, y, z, yaw = done
                msg = PoseStamped()
                msg.header.stamp = now.to_msg()
                msg.header.frame_id = "world"
                msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = x, y, z
                msg.pose.orientation.z, msg.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
                self.pub.publish(msg)
            x, y, z, yaw = trajectory(self.p, t)
            self.gz.send(self.p["model"], x, y, z, yaw)
            if t > self.p["hold_time"] + self.p["duration"] + 0.5 and not self.announced:
                self.announced = True       # il cartello e' gia' tornato nella posa iniziale
                self.fin_pub.publish(Bool(data=True))
                self.get_logger().info("marker_mover: traiettoria finita, segnalo la fine al tracker")
            if t > self.p["hold_time"] + self.p["duration"] + 2.0 and not self.done:
                self.done = True
                self.get_logger().info("marker_mover: traiettoria finita, cartello nella posa iniziale")
                raise SystemExit

    rclpy.init(args=args)
    node = MarkerMover()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()