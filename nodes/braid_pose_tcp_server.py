#!/usr/bin/env python3
"""Serves the pose of one braid-tracked object on a TCP server, for the fly CAVE Unity app.

Listens to /flydra_mainbrain/super_packets, follows a single object, converts its position to
the Unity tunnel frame and sends it, with an orientation, to every connected TCP client.

Object choice: the node stays locked to one object for as long as it is updated. When that
object is gone (no update for `object_timeout` s), it locks to the oldest object that is alive
(lowest obj_id; braid numbers objects in order of birth), as soon as there is one.

Orientation: braid does not track it. `yaw`, `pitch` and `roll` (degrees) are parameters, sent
unchanged with every line; they are meant for experimental perturbations (rotating the virtual
world around the fly). Change them while running with e.g.
    ros2 param set /braid_pose_tcp_server yaw 30.0

Protocol: the node is the TCP server (default 127.0.0.1:9870). One JSON object per line:
    {"t": 1766081234.123, "frame": 51234, "obj_id": 17, "valid": true,
     "x": 0.021, "y": 0.304, "z": -0.412, "yaw": 0.0, "pitch": 0.0, "roll": 0.0}
  x y z           Unity tunnel frame, metres: origin at the centre of the floor, +x Right wall,
                  +y up, +z Front wall (left-handed)
  yaw pitch roll  degrees, Unity convention (yaw about +y, pitch about +x, roll about +z)
  valid           false in the heartbeat lines sent 5 times a second while no object is followed;
                  those carry the orientation only (obj_id -1, position 0)

Frame conversion: tunnel = scale * R @ braid + offset, with R = `tunnel_from_braid` (9 numbers,
row by row). The default is for a braid frame with x along the tunnel toward the Front wall,
y across and z up, origin at the centre of the floor: tunnel x = -braid y, y = braid z,
z = braid x. If braid +x points to the Rear wall, use
    -p tunnel_from_braid:="[0.0,1.0,0.0, 0.0,0.0,1.0, -1.0,0.0,0.0]"

Run:
    ros2 run braid_tools braid_pose_tcp_server.py
    ros2 run braid_tools braid_pose_tcp_server.py --ros-args -p port:=9870 -p yaw:=0.0
Look at the stream:
    nc 127.0.0.1 9870
"""

import json
import math
import socket
import threading
import time

import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import ParameterDescriptor

from braid_tools.msg import FlydraMainbrainSuperPacket

HEARTBEAT_PERIOD = 0.2  # s


class BraidPoseTcpServer(Node):
    def __init__(self):
        super().__init__('braid_pose_tcp_server')

        self.declare_parameter('host', '127.0.0.1')
        self.declare_parameter('port', 9870)
        self.declare_parameter('object_timeout', 0.5)
        any_number = ParameterDescriptor(dynamic_typing=True)  # so "ros2 param set ... yaw 30" works like 30.0
        self.declare_parameter('yaw', 0.0, any_number)
        self.declare_parameter('pitch', 0.0, any_number)
        self.declare_parameter('roll', 0.0, any_number)
        self.declare_parameter('tunnel_from_braid', [0.0, -1.0, 0.0,
                                                     0.0, 0.0, 1.0,
                                                     1.0, 0.0, 0.0])
        self.declare_parameter('scale', 1.0)
        self.declare_parameter('offset', [0.0, 0.0, 0.0])

        self.last_seen = {}    # obj_id -> time.monotonic() of its last update
        self.followed = None   # obj_id the node is locked to, or None
        self.n_sent = 0

        self.clients_lock = threading.Lock()
        self.tcp_clients = []  # connected sockets

        host = self.get_parameter('host').value
        port = int(self.get_parameter('port').value)
        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server.bind((host, port))
        self.server.listen()
        threading.Thread(target=self.accept_loop, daemon=True).start()
        self.get_logger().info('Serving poses on tcp://%s:%d' % (host, port))

        self.sub = self.create_subscription(
            FlydraMainbrainSuperPacket,
            '/flydra_mainbrain/super_packets', self.super_packet_callback, 100)
        self.timer = self.create_timer(HEARTBEAT_PERIOD, self.heartbeat)

    # ------------------------------------------------------------------ TCP

    def accept_loop(self):
        while True:
            try:
                client, address = self.server.accept()
            except OSError:
                return  # server socket closed
            client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            client.setblocking(False)
            with self.clients_lock:
                self.tcp_clients.append(client)
            self.get_logger().info('Client connected: %s:%d' % address[:2])

    def send(self, message):
        data = (json.dumps(message) + '\n').encode()
        with self.clients_lock:
            for client in list(self.tcp_clients):
                try:
                    # A client that does not take a whole line at once is not keeping up: drop it,
                    # so it can never receive old poses late or half a line.
                    ok = client.send(data) == len(data)
                except OSError:
                    ok = False
                if not ok:
                    self.tcp_clients.remove(client)
                    client.close()
                    self.get_logger().info('Client disconnected')

    def close(self):
        self.server.close()
        with self.clients_lock:
            for client in self.tcp_clients:
                client.close()
            self.tcp_clients = []

    # ------------------------------------------------------------------ object choice

    def choose_object(self, now):
        """The obj_id to follow, or None. Replace this to change how the object is chosen.

        Keeps the current object while it is alive, otherwise takes the oldest alive object."""
        timeout = self.get_parameter('object_timeout').value
        for obj_id in [k for k, t in self.last_seen.items() if now - t > timeout]:
            del self.last_seen[obj_id]
        if self.followed in self.last_seen:
            return self.followed
        return min(self.last_seen) if self.last_seen else None

    def update_followed(self, now):
        chosen = self.choose_object(now)
        if chosen != self.followed:
            if chosen is None:
                self.get_logger().info('Lost object %d; waiting for a new one' % self.followed)
            elif self.followed is None:
                self.get_logger().info('Following object %d' % chosen)
            else:
                self.get_logger().info('Lost object %d; now following object %d' % (self.followed, chosen))
            self.followed = chosen

    # ------------------------------------------------------------------ messages

    def orientation(self):
        return {'yaw': float(self.get_parameter('yaw').value),
                'pitch': float(self.get_parameter('pitch').value),
                'roll': float(self.get_parameter('roll').value)}

    def to_tunnel(self, p):
        R = self.get_parameter('tunnel_from_braid').value
        s = self.get_parameter('scale').value
        t = self.get_parameter('offset').value
        return [s * (R[3 * i] * p[0] + R[3 * i + 1] * p[1] + R[3 * i + 2] * p[2]) + t[i] for i in range(3)]

    def super_packet_callback(self, super_packet):
        now = time.monotonic()
        updates = {}
        for packet in super_packet.packets:
            for obj in packet.objects:
                p = (obj.position.x, obj.position.y, obj.position.z)
                if not all(math.isfinite(v) for v in p):
                    continue
                self.last_seen[obj.obj_id] = now
                updates[obj.obj_id] = (packet, p)

        self.update_followed(now)
        if self.followed not in updates:
            return

        packet, p = updates[self.followed]
        stamp = packet.acquire_stamp.sec + packet.acquire_stamp.nanosec * 1e-9
        x, y, z = self.to_tunnel(p)
        message = {'t': stamp if stamp > 0 else time.time(),
                   'frame': int(packet.framenumber),
                   'obj_id': int(self.followed),
                   'valid': True,
                   'x': round(x, 5), 'y': round(y, 5), 'z': round(z, 5)}
        message.update(self.orientation())
        self.send(message)
        self.n_sent += 1

    def heartbeat(self):
        self.update_followed(time.monotonic())
        if self.followed is None:
            message = {'t': time.time(), 'frame': 0, 'obj_id': -1, 'valid': False, 'x': 0.0, 'y': 0.0, 'z': 0.0}
            message.update(self.orientation())
            self.send(message)


def main():
    rclpy.init()
    node = BraidPoseTcpServer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
