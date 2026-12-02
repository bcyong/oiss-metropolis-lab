"""Publish OISS records to an MQTT broker, as CloudEvents in structured mode.

DeepStream's analytics pipelines hand their results to a message broker (Kafka, MQTT,
AMQP or Redis) through nvmsgbroker, and the Metropolis microservices read them from
there. The lab does the same, except each message is an OISS CloudEvent instead of
DeepStream's own schema, so anything that reads OISS can subscribe.

The CloudEvents MQTT protocol binding allows only structured content mode on MQTT 3.1.1:
the whole event, envelope and data, is the JSON payload. Topics are
oiss/<store>/<record type>/<subject>, such as oiss/lab-tracking/ZoneMetric/entrance, so a
subscriber can take one store, one record type or one zone with a wildcard.

This is a minimal MQTT 3.1.1 client (CONNECT, QoS 0 PUBLISH, DISCONNECT) written against
the OASIS spec, so the lab needs no MQTT library. To watch the records on a Mac:

    brew install mosquitto
    mosquitto -v                                 # broker on localhost:1883
    mosquitto_sub -t 'oiss/#' -v                 # in a second terminal
"""

from __future__ import annotations

import json
import socket
import struct


def _varint(n: int) -> bytes:
    """MQTT's remaining-length encoding: 7 bits per byte, high bit set on all but the last."""
    out = bytearray()
    while True:
        byte, n = n % 128, n // 128
        out.append(byte | (0x80 if n else 0))
        if not n:
            return bytes(out)


def _str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("!H", len(b)) + b


def connect_packet(client_id: str, keepalive: int = 60) -> bytes:
    body = _str("MQTT") + bytes([4, 0x02]) + struct.pack("!H", keepalive) + _str(client_id)  # level 4, clean session
    return bytes([0x10]) + _varint(len(body)) + body


def publish_packet(topic: str, payload: bytes) -> bytes:
    body = _str(topic) + payload  # QoS 0 has no packet id
    return bytes([0x30]) + _varint(len(body)) + body


DISCONNECT = bytes([0xE0, 0x00])
CONNACK_CODES = {
    1: "unacceptable protocol version",
    2: "client id rejected",
    3: "server unavailable",
    4: "bad user name or password",
    5: "not authorized",
}


def topic_for(record: dict) -> str:
    rtype = record["type"].removeprefix("oiss.")
    return f"oiss/{record['oissstore']}/{rtype}/{record['subject']}"


class Publisher:
    def __init__(self, host: str = "localhost", port: int = 1883, client_id: str = "oiss-metropolis-lab", timeout: float = 5.0) -> None:
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.sendall(connect_packet(client_id))
        ack = self._read_exact(4)
        if ack[0] != 0x20 or ack[1] != 0x02:
            raise ConnectionError(f"expected CONNACK from {host}:{port}, got {ack.hex()}")
        if ack[3] != 0:
            raise ConnectionError(f"{host}:{port} refused the connection: {CONNACK_CODES.get(ack[3], ack[3])}")
        self.sent = 0

    def _read_exact(self, n: int) -> bytes:
        buf = b""
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("the broker closed the connection")
            buf += chunk
        return buf

    def publish(self, record: dict) -> str:
        topic = topic_for(record)
        payload = json.dumps(record, separators=(",", ":")).encode("utf-8")
        self.sock.sendall(publish_packet(topic, payload))
        self.sent += 1
        return topic

    def close(self) -> None:
        try:
            self.sock.sendall(DISCONNECT)
        finally:
            self.sock.close()

    def __enter__(self) -> "Publisher":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def parse_target(text: str) -> tuple[str, int]:
    host, _, port = text.partition(":")
    return host or "localhost", int(port or 1883)
