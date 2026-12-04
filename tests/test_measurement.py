import time

from measurement.energy_monitor import EnergyMonitor, TdpModelBackend, energy_wh_from_cpu_seconds
from measurement.resource_monitor import ResourceMonitor
from measurement.session import MeasurementSession
from measurement.token_tracker import TokenTracker, estimate_tokens


def test_resource_monitor_reports_cpu_and_ram():
    m = ResourceMonitor(0.05)
    m.start()
    x = sum(i * i for i in range(1_500_000))
    time.sleep(0.2)
    st = m.stop()
    assert st.wall_s > 0.2 and st.cpu_time_python_s > 0 and st.samples >= 1
    assert st.ram_python_peak_mb > 10 and st.cpu_percent_system_mean is not None


def test_tdp_model_formula():
    assert abs(energy_wh_from_cpu_seconds(8.0, 15.0, 8) - 15.0 * 1.0 / 3600) < 1e-12
    r = TdpModelBackend({"tdp_watts": 10}).stop(1.0, 4.0)
    assert r.kind == "estimated" and r.energy_wh > 0 and "not directly measured" in r.note


def test_energy_monitor_labels_never_measured_without_counter(settings):
    em = EnergyMonitor(settings)
    with MeasurementSession(settings, em) as m:
        sum(range(200000))
    assert m.result["energy_type"] in {"estimated", "unavailable"}     # no RAPL/NVML in test env or on Windows
    assert m.result["energy_type"] != "measured" or "rapl" in m.result["energy_method"] or "nvml" in m.result["energy_method"]


def test_unavailable_when_all_backends_disabled(settings):
    settings["measurement"]["energy"]["tdp_model"]["enabled"] = False
    em = EnergyMonitor(settings)
    em.backends = {k: v for k, v in em.backends.items() if k not in ("tdp_model", "codecarbon")}
    with MeasurementSession(settings, em) as m:
        pass
    assert m.result["energy_type"] in ("unavailable", "measured") and (m.result["energy_wh"] is None or m.result["energy_type"] == "measured")


def test_token_estimation_helper():
    assert estimate_tokens("abcd" * 10) == 10 and estimate_tokens("") == 0
    assert TokenTracker().token_source == "not_applicable"
