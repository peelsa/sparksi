# SPDX-License-Identifier: Apache-2.0

from sparksi import local_metrics as lm


def test_parse_vm_stat():
    sample = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pages free: 1000.\n"
        "Pages active: 2000.\n"
        "Pages wired down: 3000.\n"
        "Pages occupied by compressor: 1000.\n"
    )
    total = 12000 * 16384
    out = lm.parse_vm_stat(sample, total)
    assert out["mem_pct"] == 50.0
    assert out["mem_used_gib"] == round((6000 * 16384) / 1024**3, 1)


def test_parse_vm_stat_invalid():
    assert lm.parse_vm_stat("", 1024) == {}
    assert lm.parse_vm_stat("page size of 16384 bytes", 0) == {}


def test_parse_gpu_util():
    assert lm.parse_gpu_util('"PerformanceStatistics" = {"Device Utilization %"=46}') == 46.0
    assert lm.parse_gpu_util('"Device Utilization %"=150') == 100.0
    assert lm.parse_gpu_util("no gpu field here") is None


def test_compute_cpu_pct():
    assert lm.compute_cpu_pct(None, [10, 10, 80, 0]) is None
    assert lm.compute_cpu_pct([100, 50, 800, 0], [120, 60, 870, 0]) == 30.0
    assert lm.compute_cpu_pct([100, 50, 800, 0], [90, 50, 800, 0]) is None
    assert lm.compute_cpu_pct([10, 10, 80, 0], [10, 10, 80, 0]) is None
