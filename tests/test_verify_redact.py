import cv2
import numpy as np

from lab.verify import peoplenet, redact
from lab.verify.peoplenet import Box
from lp_fixture import face_detector, write_clip


def test_decode_one_face_from_a_grid():
    cov = np.zeros((1, 3, 34, 60), np.float32)
    bbox = np.zeros((1, 12, 34, 60), np.float32)
    row, col = 10, 20
    cov[0, 2, row, col] = 0.9  # face
    cx, cy = (col * 16 + 0.5) / 35, (row * 16 + 0.5) / 35
    bbox[0, 8:12, row, col] = [cx - 300 / 35, cy - 150 / 35, 340 / 35 - cx, 190 / 35 - cy]
    (b,) = peoplenet.decode(cov, bbox, (1920, 1088))
    assert b.label == "face" and abs(b.x1 - 600) < 1 and abs(b.y1 - 300) < 1 and abs(b.x2 - 680) < 1 and abs(b.y2 - 380) < 1


def test_nms_keeps_the_best_of_overlapping_boxes():
    boxes = [Box("face", 0.5, 0, 0, 10, 10), Box("face", 0.9, 1, 1, 11, 11), Box("person", 0.4, 0, 0, 10, 10)]
    kept = peoplenet.nms(boxes)
    assert [b.score for b in kept] == [0.9, 0.4]


def test_faces_mode_blurs_heads_of_people_too():
    person = Box("person", 0.8, 100, 100, 160, 300)
    (head,) = redact.regions([person], "faces")
    assert head.y1 == 100 and head.y2 < 200 and head.x1 > 100
    assert redact.regions([person], "people") == [person]


def test_redaction_removes_the_face_and_keeps_the_rest(tmp_path):
    clip = redact.read_clip(write_clip(tmp_path / "c.mp4"))
    out, count = redact.redact(clip, face_detector)
    assert count == len(clip.frames)
    before, after = clip.frames[0], out.frames[0]
    (face,) = face_detector(before)
    region = (slice(int(face.y1) + 2, int(face.y2) - 1), slice(int(face.x1) + 2, int(face.x2) - 1))  # inside the face
    edges = lambda f: cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.CV_64F)[region].var()  # noqa: E731
    assert edges(after) < edges(before) / 20  # the face's fine detail is gone
    assert np.array_equal(before[110:, :], after[110:, :])  # away from the face, nothing changes
    sha = redact.write_clip(out, tmp_path / "evidence" / "e.mp4")
    assert len(sha) == 64 and (tmp_path / "evidence" / "e.mp4").stat().st_size > 0
    assert [i for i, _ in redact.sample(out, 4)] == [0, 4, 7, 11]
