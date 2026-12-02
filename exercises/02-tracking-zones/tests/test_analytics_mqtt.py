"""The MQTT publisher against a tiny fake broker on localhost."""

import json
import socket
import threading

from tracking_zones.mqtt import Publisher, _varint, topic_for


def read_packet(conn):
    head = conn.recv(1)
    n, mult = 0, 1
    while True:
        b = conn.recv(1)[0]
        n += (b & 0x7F) * mult
        mult *= 128
        if not b & 0x80:
            break
    body = b""
    while len(body) < n:
        body += conn.recv(n - len(body))
    return head[0], body


def test_varint_matches_the_spec_examples():
    assert _varint(0) == b"\x00" and _varint(127) == b"\x7f"
    assert _varint(128) == b"\x80\x01" and _varint(16383) == b"\xff\x7f" and _varint(2097152) == b"\x80\x80\x80\x01"


def test_publishes_a_record_as_a_structured_cloudevent():
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    got = {}

    def broker():
        conn, _ = server.accept()
        kind, body = read_packet(conn)
        got["connect"] = (kind, body)
        conn.sendall(bytes([0x20, 0x02, 0x00, 0x00]))
        got["publish"] = read_packet(conn)
        got["disconnect"] = conn.recv(2)
        conn.close()

    t = threading.Thread(target=broker)
    t.start()
    record = {"type": "oiss.ZoneMetric", "oissstore": "lab-tracking", "subject": "front-end", "data": {"metrics": {"queueLength": 3}}}
    with Publisher("127.0.0.1", server.getsockname()[1], client_id="test") as pub:
        assert pub.publish(record) == "oiss/lab-tracking/ZoneMetric/front-end"
    t.join(5)
    server.close()

    kind, body = got["connect"]
    assert kind == 0x10 and body[:6] == b"\x00\x04MQTT" and body[6] == 4
    kind, body = got["publish"]
    assert kind == 0x30
    n = int.from_bytes(body[:2], "big")
    assert body[2 : 2 + n].decode() == topic_for(record)
    assert json.loads(body[2 + n :]) == record
    assert got["disconnect"] == b"\xe0\x00"
