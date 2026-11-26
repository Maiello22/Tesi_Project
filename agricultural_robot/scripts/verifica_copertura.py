#!/usr/bin/env python3
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2 as pc2

# nome: (x, y, semilato_in_pianta, altezza_vera): posizioni del mondo (base_link = origine del mondo)
OBS = {
    'vicino_202': (0.90, 0.00, 0.14, 0.90),
    'vicino_204': (-0.30, -0.80, 0.14, 0.90),
    'colonna':    (0.55, -0.55, 0.10, 1.40),
    'basso':      (-0.55, -0.55, 0.17, 0.25),
    'cilindro':   (-0.60, -0.20, 0.13, 0.60),
    'controllo':  (1.60, 1.60, 0.22, 0.50),
}


class Verifica(Node):
    def __init__(self):
        super().__init__('verifica_copertura')
        self.create_subscription(PointCloud2, '/obstacles/points', self.cb, 1)

    def cb(self, msg):
        p = np.array([[a, b, c] for a, b, c in
                      pc2.read_points(msg, field_names=('x', 'y', 'z'), skip_nans=True)])
        print(f'frame {msg.header.frame_id}, voxel totali {len(p)}')
        for nome, (x, y, r, h) in OBS.items():
            q = p[(abs(p[:, 0] - x) < r) & (abs(p[:, 1] - y) < r)]
            if len(q):
                print(f'{nome:11s} voxel {len(q):4d}  z da {q[:,2].min():.2f} a {q[:,2].max():.2f}  (altezza vera {h:.2f})')
            else:
                print(f'{nome:11s} nessun voxel')
        rclpy.shutdown()


rclpy.init()
rclpy.spin(Verifica())