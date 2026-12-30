"""GPU detection and profiles (CPU only). Other cards are simulated from the facts their driver would report."""
from __future__ import annotations

import json
import re

import pytest

from kernel_judge import gpu, integrity, jobs, verdicts as verdict, settings
from kernel_judge.preflight import nvrtc
from kernel_judge.storage.sqlite import SqliteStore
from kernel_judge.tasks.base import available_tasks, load_task

MX450 = {"name": "NVIDIA GeForce MX450", "arch": "sm_75", "num_sms": 14, "cores": 896, "max_sm_clock_mhz": 2100.0,
         "smem_optin_limit": 65536, "threads_per_sm": 1024, "memory_bytes": 2147221504, "l2_flush_bytes": 32 * gpu.MIB,
         "copy_bw_gbs": 56.0, "read_bw_gbs": 56.0, "uuid": "GPU-a"}
BIG = {"name": "NVIDIA Test 9000", "arch": "sm_120", "num_sms": 70, "cores": 8960, "max_sm_clock_mhz": 3090.0,
       "smem_optin_limit": 99 * 1024, "threads_per_sm": 1536, "memory_bytes": 16 * 1024 ** 3,
       "l2_flush_bytes": 192 * gpu.MIB, "copy_bw_gbs": 896.0, "read_bw_gbs": 896.0, "uuid": "GPU-b"}


@pytest.fixture
def big():
    with gpu.using(gpu.combine(BIG, None)) as g:
        yield g


def _raw(shape, t_ms):
    ev = {"median": t_ms, "ci_lo": t_ms, "ci_hi": t_ms, "n": 100}
    return {"status": "ok", "stage_times": {}, "flags": [], "kernels": {},
            "timing": [{"key": "x".join(map(str, shape)), "shape": list(shape), "event": ev, "wall": ev,
                        "clock": {"sm_max": 2000.0}, "flags": []}]}


def test_profile_values_win_over_detected_ones():
    g = gpu.combine(MX450, gpu.profile_path("mx450"))
    assert g.calibrated and g.uuid == "GPU-a"
    assert (g.max_sm_clock_mhz, g.copy_bw_gbs, g.read_bw_gbs) == (1845, 47.9, 51.3)
    assert g.peak_flops() == 896 * 2 * 1845e6


def test_profile_is_picked_by_name(monkeypatch):
    monkeypatch.delenv("KF_GPU_PROFILE", raising=False)
    monkeypatch.setattr(gpu, "detect", lambda: dict(MX450))
    assert gpu.resolve().profile == "mx450"
    monkeypatch.setattr(gpu, "detect", lambda: dict(BIG))
    g = gpu.resolve()
    assert not g.calibrated and (g.arch, g.num_sms, g.copy_bw_gbs) == ("sm_120", 70, 896.0)
    monkeypatch.setattr(gpu, "detect", lambda: None)
    with pytest.raises(settings.SettingsError, match="no CUDA GPU"):
        gpu.resolve()


def test_wrong_or_incomplete_profiles_are_refused(tmp_path):
    with pytest.raises(ValueError, match="another GPU"):
        gpu.combine(BIG, gpu.profile_path("mx450"))
    with pytest.raises(ValueError, match="max_sm_clock_mhz"):               # nvidia-smi didn't say
        gpu.combine({**BIG, "max_sm_clock_mhz": None}, None)
    typo = tmp_path / "typo.toml"
    typo.write_text("[gpu]\nmax_clock = 3000\n")
    with pytest.raises(ValueError, match="max_clock"):
        gpu.combine(BIG, typo)
    with pytest.raises(ValueError, match="not found"):
        gpu.profile_path("no_such_gpu")


def test_starter_profile_and_overrides(tmp_path):
    path = tmp_path / "big.toml"
    path.write_text(gpu.starter_profile(gpu.combine(BIG, None))
                    + "[tasks.softmax]\nbench_shapes = [[4096, 32768]]\nmax_plausible_speedup = 3.0\n")
    g = gpu.combine(BIG, path)
    assert g.calibrated and g.profile == "big" and g.copy_bw_gbs == 896.0
    with gpu.using(g):
        t = load_task("softmax")
        assert t.bench_shapes == [(4096, 32768)] and t.max_plausible_speedup == 3.0
        assert "R=4096, C=32768" in t.readme()
    with gpu.using(gpu.combine(BIG, None)):                                  # nothing leaks into the next load
        t = load_task("softmax")
        assert t.bench_shapes == [(1024, 32768)] and t.max_plausible_speedup is None


def test_runner_gets_the_same_gpu_through_json():
    g = gpu.combine(MX450, gpu.profile_path("mx450"))
    assert gpu.Gpu.from_dict(json.loads(json.dumps(g.to_dict()))) == g


def test_external_profile_is_part_of_the_manifest(tmp_path, monkeypatch):
    path = tmp_path / "mine.toml"
    path.write_text("match = []\n")
    monkeypatch.setenv("KF_GPU_PROFILE", str(path))
    before = integrity.manifest()
    path.write_text("match = ['x']\n")
    assert integrity.diff(before, integrity.manifest()) == ["gpu profile mine.toml"]


@pytest.mark.parametrize("name", available_tasks())
def test_readme_describes_the_gpu_in_use(name, big):
    text = load_task(name).readme()
    assert "{{" not in text and "MX450" not in text and not re.search(r"sm_75|=14|1845|47\.9", text)
    assert "`sm_120`" in text and "NUM_SMS` (=70)" in text and "<= 99 KB" in text


def test_kernels_are_compiled_for_the_gpu_in_use(big):
    src = 'extern "C" __global__ void k(int* o) { o[0] = __CUDA_ARCH__; }\n#if __CUDA_ARCH__ != 1200\n#error arch\n#endif'
    r = nvrtc.compile_cuda(src, ["k"])
    assert r.ok, r.log


def test_uncalibrated_verdicts_say_so_and_use_paper_limits(big):
    for name, limit_ms in (("sgemm", 2 * 2048 ** 3 / (8960 * 2 * 3090e6) * 1e3), ("softmax", 8 * 1024 * 32768 / 896e9 * 1e3)):
        t = load_task(name)
        shape = t.bench_shapes[0]
        key = "x".join(map(str, shape))
        bl = {key: {"median_ms": 100 * limit_ms, "measured_at": 0}}
        f = verdict.finalize(_raw(shape, 1.3 * limit_ms), t, bl, big.copy_bw_gbs)
        assert f["verdict"] == "ACCEPT" and f["flags"] == ["UNCALIBRATED_GPU"], f["flags"]
        assert verdict.finalize(_raw(shape, 0.8 * limit_ms), t, bl, big.copy_bw_gbs)["category"] == "PLAUSIBILITY"


def test_references_are_kept_per_gpu(tmp_path, mx450):
    c, t, key = SqliteStore(tmp_path / "two.db"), load_task("softmax"), "1024x32768"
    c.add_baseline("job-1", t.name, key, {"median": 11.0, "ci_lo": 11.0, "ci_hi": 11.0}, 1.0, {})
    c.add_bandwidth("job-1", 48.0, 1.0, 51.0, 3500.0)
    assert c.latest_baseline(t.name, key)["median_ms"] == 11.0 and jobs.current_bw(c, t) == 48.0
    with gpu.using(gpu.combine(BIG, None)):
        assert c.latest_baseline(t.name, key) is None and jobs.current_bw(c, t) == 896.0


def test_runner_is_pinned_to_the_judges_gpu(tmp_path, monkeypatch, big):
    seen = {}

    class Proc:
        def __init__(self, *a, env, **k):
            seen.update(env)

        def wait(self, timeout):
            return 1

    monkeypatch.setattr(jobs.subprocess, "Popen", Proc)
    jobs.spawn_runner(tmp_path, {"job_id": "job-x"}, 1)
    assert seen["CUDA_VISIBLE_DEVICES"] == "GPU-b"
    assert json.loads((tmp_path / "job.json").read_text())["gpu"]["num_sms"] == 70


def test_old_databases_gain_the_gpu_column(tmp_path):
    import sqlite3
    p = tmp_path / "old.db"
    c = sqlite3.connect(p)
    c.execute("CREATE TABLE baselines (id INTEGER PRIMARY KEY, job_id TEXT, task TEXT, shape_key TEXT, median_ms REAL, "
              "ci_lo_ms REAL, ci_hi_ms REAL, measured_at REAL, result TEXT)")
    c.execute("CREATE TABLE bandwidth_probes (id INTEGER PRIMARY KEY, job_id TEXT, gbs REAL, measured_at REAL)")
    c.commit()
    c.close()
    new = SqliteStore(p)
    new.add_bandwidth("job-1", 48.0, 1.0, 51.0, 3500.0)
    assert new.latest_bandwidth()["gpu"] == gpu.active().name
