import cv2
import numpy as np

from lab.detectors.boxes import Detection
from lab.detectors.models import Detector
from lp_fixture import face_detector, write_clip
from lp_verify import redact
from lp_verify.faces import SPEC, FaceDetector


class _Tensor:
    def __init__(self, name, shape):
        self.name, self.shape, self.type = name, shape, "tensor(float)"


class _Session:
    """Stands in for ONNX Runtime: returns a PeopleNet grid with one face in it."""

    def __init__(self, cov, bbox):
        self.outs = [cov, bbox]

    def get_inputs(self):
        return [_Tensor("input_1:0", [1, 3, 544, 960])]

    def get_outputs(self):
        return [_Tensor("output_cov/Sigmoid:0", [1, 3, 34, 60]), _Tensor("output_bbox/BiasAdd:0", [1, 12, 34, 60])]

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def run(self, names, feed):
        return self.outs


def test_face_detector_finds_a_face_with_the_shared_peoplenet_decoder():
    cov = np.zeros((1, 3, 34, 60), np.float32)
    bbox = np.zeros((1, 12, 34, 60), np.float32)
    row, col = 10, 20
    cov[0, 2, row, col] = 0.9  # face
    cx, cy = (col * 16 + 0.5) / 35, (row * 16 + 0.5) / 35
    bbox[0, 8:12, row, col] = [cx - 300 / 35, cy - 150 / 35, 340 / 35 - cx, 190 / 35 - cy]
    faces = FaceDetector(detector=Detector(SPEC, session=_Session(cov, bbox), labels=("person", "bag", "face")))
    (b,) = faces(np.zeros((1088, 1920, 3), np.uint8))
    assert b.label == "face" and abs(b.x1 - 600) < 1 and abs(b.y1 - 300) < 1 and abs(b.x2 - 680) < 1 and abs(b.y2 - 380) < 1
    assert faces.provenance == {"name": "PeopleNet", "version": "deployable_quantized_onnx_v2.6.3"}


def test_faces_mode_blurs_heads_of_people_too():
    person = Detection("person", 0.8, 100, 100, 160, 300)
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
