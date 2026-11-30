import os
import pickle

import numpy as np
import pytest

from lab.verify import poselift, safe_pickle
from lp_fixture import poselift_video


def test_safe_pickle_loads_numpy_and_refuses_code(tmp_path):
    data = {0: {1: [np.arange(4.0), np.ones((17, 3))]}}
    assert np.array_equal(safe_pickle.loads(pickle.dumps(data))[0][1][1], np.ones((17, 3)))

    class Evil:
        def __reduce__(self):
            return (os.getcwd, ())

    with pytest.raises(safe_pickle.UnsafePickle):
        safe_pickle.loads(pickle.dumps(Evil()))


def test_box_format_is_inferred_from_keypoints(tmp_path):
    pkl, npy = poselift_video(tmp_path, "C1_001", conceal=False)
    v = poselift.load_video(pkl, npy)
    box = v.boxes[7][0]
    assert box.tolist() == [60.0, 50.0, 200.0, 330.0]  # XYWH read as corners


def test_rule_fires_on_reach_then_conceal_and_not_on_normal(tmp_path):
    vids = [poselift.load_video(*poselift_video(tmp_path, n, c)) for n, c in (("C1_001", True), ("C2_002", False))]
    alerts = poselift.detect(vids[0])
    assert len(alerts) == 1 and alerts[0].wrist == "right" and 30 <= alerts[0].reach_frame < 40
    assert poselift.detect(vids[1]) == []

    s, _ = poselift.score(vids)
    assert s.alerts == 1 and s.true_alerts == 1 and s.event_recall == 1.0 and s.event_precision == 1.0
    assert s.alerts_on_normal_videos == 0 and s.frame_recall > 0.5
    assert "Event recall" in poselift.report(s, poselift.Rule())


def test_find_videos_pairs_labels(tmp_path):
    poselift_video(tmp_path / "Test", "C3_010", True)
    (pkl, npy), = poselift.find_videos(tmp_path)
    assert pkl.stem == npy.stem == "C3_010"
