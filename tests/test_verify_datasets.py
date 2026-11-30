from lab.verify import intel, retailaction
from lp_fixture import intel_dataset, retailaction_dataset


def test_intel_descriptions_and_concealment(tmp_path):
    clips = {c.id: c for c in intel.find_clips(intel_dataset(tmp_path))}
    assert set(clips) == {"clip_conceal", "clip_normal", "clip_not"}
    assert clips["clip_conceal"].concealment
    assert not clips["clip_normal"].concealment
    assert not clips["clip_not"].concealment  # negated
    assert "basket" in clips["clip_normal"].description


def test_retailaction_sweep_rule(tmp_path):
    samples = {s.id: s for s in retailaction.find_samples(retailaction_dataset(tmp_path))}
    assert len(samples["sample_00001"].takes) == 3
    assert retailaction.is_sweep(samples["sample_00001"])
    assert not retailaction.is_sweep(samples["sample_00003"])  # three takes, far apart
    assert not retailaction.is_sweep(samples["sample_00002"])
    assert retailaction.is_sweep(samples["sample_00003"], retailaction.SweepRule(min_takes=3, radius=1.2))

    sweeps, controls = retailaction.candidates(list(samples.values()), controls=5)
    assert [s.id for s in sweeps] == ["sample_00001"]
    assert [s.id for s in controls] == ["sample_00002"]  # the only single-take clip
