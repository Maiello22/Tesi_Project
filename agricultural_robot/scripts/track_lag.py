#!/usr/bin/env python3
# Misura quanto il robot resta dietro al comando del CLIK.
# Uso: python3 track_lag.py [secondi]   (default 8)
# Avvia lo script, poi lancia il movimento (move_rel.py ...) entro pochi secondi.
# Stampa, per ogni giunto, l'errore massimo comando-misura [rad] e il ritardo stimato [ms].
import sys
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
          'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
T = float(sys.argv[1]) if len(sys.argv) > 1 else 8.0

rclpy.init()
n = Node('track_lag')
cmd, meas = [], []

def on_cmd(m):
    cmd.append((n.get_clock().now().nanoseconds * 1e-9, list(m.data)))

def on_js(m):
    d = dict(zip(m.name, m.position))
    if all(j in d for j in JOINTS):
        meas.append((n.get_clock().now().nanoseconds * 1e-9, [d[j] for j in JOINTS]))

n.create_subscription(Float64MultiArray, '/forward_position_controller/commands', on_cmd, 10)
n.create_subscription(JointState, '/joint_states', on_js, qos_profile_sensor_data)

t0 = n.get_clock().now().nanoseconds * 1e-9
print(f'Registro per {T:.0f} s: lancia ora il movimento...')
while n.get_clock().now().nanoseconds * 1e-9 - t0 < T:
    rclpy.spin_once(n, timeout_sec=0.05)
rclpy.shutdown()

if len(cmd) < 10 or len(meas) < 10:
    sys.exit('Dati insufficienti: controlla che CLIK e driver siano attivi.')

tc = np.array([c[0] for c in cmd]); qc = np.array([c[1] for c in cmd])
tm = np.array([c[0] for c in meas]); qm = np.array([c[1] for c in meas])
dt = 0.005
grid = np.arange(max(tc[0], tm[0]), min(tc[-1], tm[-1]), dt)
qc_g = np.stack([np.interp(grid, tc, qc[:, j]) for j in range(6)], axis=1)
qm_g = np.stack([np.interp(grid, tm, qm[:, j]) for j in range(6)], axis=1)

shifts = np.arange(0, 100)           # 0..495 ms
print('giunto                 err max [rad]   ritardo stimato [ms]')
for j in range(6):
    err = np.abs(qc_g[:, j] - qm_g[:, j]).max()
    best, best_s = None, 0
    for s in shifts:
        a = qc_g[:len(grid) - s, j]
        b = qm_g[s:, j]
        r = np.sqrt(np.mean((a - b) ** 2))
        if best is None or r < best:
            best, best_s = r, s
    print(f'{JOINTS[j]:22s} {err:10.5f}      {best_s * dt * 1000:6.0f}')
print(f'(campioni: {len(cmd)} comandi, {len(meas)} misure)')