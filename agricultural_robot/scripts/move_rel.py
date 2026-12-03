import sys, time, rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped

dx, dy, dz = (float(a) for a in sys.argv[1:4])
rclpy.init()
n = Node('move_rel')
cur = []
n.create_subscription(PoseStamped, '/clik/current_pose', lambda m: cur.append(m), 10)
pub = n.create_publisher(PoseStamped, '/clik/target_pose', 10)
while not cur:
    rclpy.spin_once(n, timeout_sec=0.1)
while pub.get_subscription_count() == 0:
    time.sleep(0.05)
t = PoseStamped()
t.header.frame_id = 'base_link'
t.pose = cur[-1].pose
t.pose.position.x += dx
t.pose.position.y += dy
t.pose.position.z += dz
pub.publish(t)
print('target', t.pose.position.x, t.pose.position.y, t.pose.position.z)
time.sleep(0.5)
rclpy.shutdown()
