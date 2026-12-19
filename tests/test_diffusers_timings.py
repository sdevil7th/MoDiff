from copy import deepcopy

import pytest

from scripts.compare_diffusers_timings import compare


def timings():
    common = [
        dict(case=f"seed{i}", model="test/model", revision="f" * 40, device="mps:0",
             dtype="float16", steps=12, res=512, seed=i, wall=i, rgb=f"{i:064x}")
        for i in range(1, 6)
    ]
    direct = [dict(row, pipeline=row["wall"]) for row in common]
    worker = [dict(row, id=str(row["seed"]), runtime={"elapsedSeconds": 1}) for row in common]
    return direct, worker


def test_changed_seed_comparison_separates_cache_and_outliers():
    reference, worker = timings()
    worker[-1]["wall"] = 900
    worker.append({"case": "repeat", "wall": 0.01})
    result = compare(reference, worker)
    assert result["modiffSeconds"] == {"min": 1, "max": 900, "median": 3}
    assert result["medianRatio"] == 1 and not result["changedPixels"]
    worker[1]["rgb"] = "e" * 64
    assert compare(reference, worker)["changedPixels"] == ["seed2"]


@pytest.mark.parametrize("bad", [
    {"case": "seed2"}, {"seed": 2}, {"id": "2"}, {"revision": "b" * 40}, {"steps": 0},
    {"device": "cuda:0"}, {"promptSha256": "a" * 64}, {"wall": float("nan")}, {"res": 256},
    {"runtime": {"timingExcludedReason": "cached_generation", "elapsedSeconds": 1}},
    {"runtime": {"clockDiscontinuitySeconds": 5, "elapsedSeconds": 1}}, {"attention": [{"status": "cached"}]},
])
def test_unmatched_or_reused_trials_are_rejected(bad):
    reference, worker = timings()
    worker[0].update(deepcopy(bad))
    with pytest.raises(ValueError):
        compare(reference, worker)


@pytest.mark.parametrize("bad", [
    {"clock": 1.0, "observed": 2.0}, {"clock": 3.5, "observed": 1.0},
    {"clock": 1.0}, {"observed": 1.0}, {"clock": float("nan"), "observed": 1.0},
    {"pipeline": True}, {"pipeline": -1}, {"pipeline": "1"}, {"pipeline": float("inf")},
])
def test_direct_timing_needs_valid_durations_and_consistent_clocks(bad):
    reference, worker = timings()
    reference[0].update(bad)
    with pytest.raises(ValueError):
        compare(reference, worker)


@pytest.mark.parametrize("elapsed", [-1, False, True, float("nan"), float("inf"), "1"])
def test_worker_needs_real_elapsed_seconds(elapsed):
    reference, worker = timings()
    worker[0]["runtime"]["elapsedSeconds"] = elapsed
    with pytest.raises(ValueError):
        compare(reference, worker)
