"""
Generate SIMULATED datasets for implementing the QChainMED method in Jupyter.
The original pilot data of Frontera-Bergas et al. (2025) were not published, so the
10-second sensor streams are synthetic, built from the article's parameters.
Small tables taken from the article (power profile, BLE coverage, latency, thresholds)
are the published values.
Run:  python generate_dataset.py      (fixed random seed -> same data every time)
"""
import numpy as np, pandas as pd, os
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(OUT, exist_ok=True)
DT = 10                      # sensing period (s), as in the article
DAYS = 7
N = DAYS * 24 * 3600 // DT   # 60 480 samples per sensor

def tri(phase):              # triangular wave in [-1, 1] (compressor on/off cycle)
    return 2 * np.abs(2 * (phase - np.floor(phase + 0.5))) - 1

def approach(x, target, tau_s):   # first-order approach towards a target temperature
    a = 1 - np.exp(-DT / tau_s)
    return x + a * (target - x)

def simulate(name, sensors, start, ambient_c, power_cuts, other_incidents, p_ble, rng):
    t = pd.date_range(start, periods=N, freq=f"{DT}s")
    hours = t.hour.values + t.minute.values / 60
    frames = []
    for sp in sensors:
        sid = sp["sensor_id"]
        k = np.arange(N)
        # --- normal fridge behaviour --------------------------------------------------
        period = sp["cycle_min"] * 60 / DT
        base = sp["setpoint"] + sp["cycle_amp"] * tri(k / period + rng.random())
        base += 0.25 * np.sin(2 * np.pi * (hours - 15) / 24)          # small daily drift
        label = np.array(["normal"] * N, dtype=object)
        # door openings (more during the day)
        door_bump = np.zeros(N); uv = np.zeros(N); rh_bump = np.zeros(N)
        for d in range(DAYS):
            n_open = rng.poisson(sp["door_per_day"])
            for _ in range(n_open):
                hh = rng.uniform(6.5, 22.5)
                i0 = int((d * 24 + hh) * 3600 / DT)
                dur = max(1, int(rng.uniform(15, 90) / DT))
                amp = rng.uniform(1.5, 4.5) * sp["door_sensitivity"]
                i1 = min(N, i0 + dur)
                ramp = np.linspace(0, amp, i1 - i0)
                door_bump[i0:i1] = np.maximum(door_bump[i0:i1], ramp)
                tail = np.arange(0, min(N - i1, 360))                 # decay over ~1 h
                door_bump[i1:i1 + len(tail)] = np.maximum(door_bump[i1:i1 + len(tail)], amp * np.exp(-tail * DT / 400))
                uv[i0:i1] = rng.uniform(0.2, 0.8)                     # fridge light / room light
                rh_bump[i0:i1 + 30] = np.maximum(rh_bump[i0:i1 + 30], rng.uniform(3, 8))
                label[i0:i1] = "door_open"
        true_t = base + door_bump
        # --- incidents (ground truth) -------------------------------------------------
        incidents = [x for x in power_cuts + other_incidents if x["sensor_id"] == sid]
        for inc in incidents:
            i0 = int(inc["start_h"] * 3600 / DT); i1 = min(N, i0 + int(inc["dur_h"] * 3600 / DT))
            x = true_t[i0]
            if inc["type"] in ("power_cut", "left_out"):
                target, tau = (ambient_c if inc["type"] == "power_cut" else inc["ambient"]), inc["tau_s"]
            else:  # freeze
                target, tau = inc["target"], inc["tau_s"]
            for i in range(i0, i1):
                x = approach(x, target, tau); true_t[i] = x
            # recovery back to normal fridge temperature
            i = i1
            while i < N and abs(x - true_t[i]) > 0.15:
                x = approach(x, true_t[i], 1800); true_t[i] = x; label[i] = inc["type"] + "_recovery"; i += 1
            label[i0:i1] = inc["type"]
            if inc["type"] == "left_out":
                uv[i0:i1] = rng.uniform(2, 5, i1 - i0)
        # --- measurement: noise + rare glitches ---------------------------------------
        meas_t = true_t + rng.normal(0, 0.1, N)
        g = rng.random(N) < 1.2e-4
        meas_t[g] += rng.choice([-1, 1], g.sum()) * rng.uniform(8, 15, g.sum())
        label[g & (label == "normal")] = "sensor_glitch"
        rh = sp["rh_base"] + rh_bump + rng.normal(0, 1.2, N)
        rh = np.clip(rh, 20, 99)
        # --- handling: drops (<1 s) and shakes (>=1 s) ---------------------------------
        acc_peak = np.zeros(N); acc_dur = np.zeros(N)
        n_handle = rng.poisson(sp["handling_per_day"] * DAYS)
        for _ in range(n_handle):
            i = rng.integers(0, N)
            if rng.random() < 0.35:
                acc_dur[i] = round(rng.uniform(0.2, 0.9), 2); acc_peak[i] = round(rng.uniform(2.0, 4.5), 2)
            else:
                acc_dur[i] = round(rng.uniform(1.2, 6.0), 2); acc_peak[i] = round(rng.uniform(0.6, 1.8), 2)
        # --- BLE reception at the gateway (busy radio in the afternoon) ----------------
        busy = (hours >= 11) & (hours <= 19)
        p = np.where(busy, p_ble["busy"], p_ble["quiet"]) - sp["shelf_penalty"]
        received = rng.random(N) < p
        df = pd.DataFrame({
            "timestamp": t, "dataset": name, "sensor_id": sid, "shelf": sp["shelf"],
            "temperature_c": np.where(received, np.round(meas_t, 2), np.nan),
            "humidity_rh": np.where(received, np.round(rh, 1), np.nan),
            "uv_index": np.where(received, np.round(uv, 2), np.nan),
            "accel_peak_g": np.where(received, acc_peak, np.nan),
            "accel_duration_s": np.where(received, acc_dur, np.nan),
            "ble_received": received.astype(int),
            "true_temperature_c": np.round(true_t, 3),
            "event_label": label})
        frames.append(df)
    return pd.concat(frames, ignore_index=True)

rng = np.random.default_rng(2025)

# ---------------- Dataset A: Mediterranean homes (like the Son Espases pilot) -------------
sensors_A = [
 dict(sensor_id="A-S1", shelf="door",    setpoint=5.2, cycle_amp=1.3, cycle_min=45, door_per_day=10, door_sensitivity=1.3, rh_base=55, handling_per_day=1.0, shelf_penalty=0.00),
 dict(sensor_id="A-S2", shelf="upper",   setpoint=4.6, cycle_amp=1.0, cycle_min=50, door_per_day=8,  door_sensitivity=0.8, rh_base=62, handling_per_day=0.8, shelf_penalty=0.02),
 dict(sensor_id="A-S3", shelf="central", setpoint=5.0, cycle_amp=1.1, cycle_min=40, door_per_day=9,  door_sensitivity=0.9, rh_base=72, handling_per_day=0.8, shelf_penalty=0.04),
 dict(sensor_id="A-S4", shelf="door",    setpoint=5.6, cycle_amp=1.5, cycle_min=55, door_per_day=12, door_sensitivity=1.4, rh_base=75, handling_per_day=1.2, shelf_penalty=0.00),
 dict(sensor_id="A-S5", shelf="central", setpoint=4.8, cycle_amp=0.9, cycle_min=38, door_per_day=7,  door_sensitivity=0.9, rh_base=78, handling_per_day=0.6, shelf_penalty=0.05)]
power_A = [dict(sensor_id="A-S2", type="power_cut", start_h=2*24+10, dur_h=6.0, tau_s=7200)]
other_A = [dict(sensor_id="A-S4", type="freeze",   start_h=4*24+2,  dur_h=3.0, target=-2.0, tau_s=2400),
           dict(sensor_id="A-S5", type="left_out", start_h=5*24+13, dur_h=2.0, ambient=29.0, tau_s=1500)]
A = simulate("A_mediterranean", sensors_A, "2025-07-07 00:00:00", 24.0, power_A, other_A, {"busy": 0.83, "quiet": 0.95}, rng)

# ---------------- Dataset B: warm-climate rural homes, frequent power cuts ----------------
sensors_B = [
 dict(sensor_id="B-S1", shelf="door",    setpoint=5.8, cycle_amp=1.8, cycle_min=35, door_per_day=14, door_sensitivity=1.5, rh_base=74, handling_per_day=1.5, shelf_penalty=0.00),
 dict(sensor_id="B-S2", shelf="upper",   setpoint=5.0, cycle_amp=1.4, cycle_min=42, door_per_day=10, door_sensitivity=1.0, rh_base=79, handling_per_day=1.0, shelf_penalty=0.02),
 dict(sensor_id="B-S3", shelf="central", setpoint=5.4, cycle_amp=1.6, cycle_min=38, door_per_day=11, door_sensitivity=1.1, rh_base=82, handling_per_day=1.2, shelf_penalty=0.03),
 dict(sensor_id="B-S4", shelf="central", setpoint=4.9, cycle_amp=1.2, cycle_min=48, door_per_day=9,  door_sensitivity=1.0, rh_base=70, handling_per_day=0.8, shelf_penalty=0.03),
 dict(sensor_id="B-S5", shelf="door",    setpoint=6.0, cycle_amp=1.9, cycle_min=33, door_per_day=15, door_sensitivity=1.6, rh_base=85, handling_per_day=1.8, shelf_penalty=0.00)]
power_B = [dict(sensor_id="B-S1", type="power_cut", start_h=1*24+18, dur_h=3.0, tau_s=5400),
           dict(sensor_id="B-S2", type="power_cut", start_h=3*24+9,  dur_h=5.0, tau_s=5400),
           dict(sensor_id="B-S3", type="power_cut", start_h=2*24+20, dur_h=1.5, tau_s=5400),
           dict(sensor_id="B-S5", type="power_cut", start_h=5*24+11, dur_h=7.0, tau_s=5400)]
other_B = [dict(sensor_id="B-S4", type="left_out", start_h=4*24+12, dur_h=1.5, ambient=31.0, tau_s=1200)]
B = simulate("B_warm_rural", sensors_B, "2026-03-02 00:00:00", 28.0, power_B, other_B, {"busy": 0.93, "quiet": 0.97}, rng)

A.to_csv(f"{OUT}/sensor_stream_A_mediterranean.csv.gz", index=False, compression="gzip")
B.to_csv(f"{OUT}/sensor_stream_B_warm_rural.csv.gz", index=False, compression="gzip")
inc = pd.DataFrame([dict(dataset="A_mediterranean", **x) for x in power_A + other_A] + [dict(dataset="B_warm_rural", **x) for x in power_B + other_B])
inc.to_csv(f"{OUT}/incidents_ground_truth.csv", index=False)

# ---------------- simulated week of message delivery (WiFi vs LoRa) ----------------------
days = pd.date_range("2025-07-07", periods=7, freq="D")
wifi = [148, 148, 148, 121, 148, 148, 96]       # no retransmission: whole-day losses on outage days
lora = [146, 147, 145, 146, 147, 146, 145]       # network-level retransmission: small, steady losses
pd.DataFrame({"date": days.date, "expected": 148, "received_wifi": wifi, "received_lora": lora}).to_csv(f"{OUT}/message_delivery_week_simulated.csv", index=False)

# ---------------- PUBLISHED values from the article --------------------------------------
pd.DataFrame({"task": ["BLE broadcast", "Temperature & humidity acquisition", "Base current (deep sleep)", "Accelerometer and light sensors (per event)"],
              "charge_rate_uC_per_s": [2.16, 1.84, 4.24, None], "charge_per_event_uC": [None, None, None, 2380]}).to_csv(f"{OUT}/power_profile_article.csv", index=False)
cov = []
for slot, rows in {"14:00_high_occupancy": [("door", 1, 85.6, 78.3, 92.7), ("door", 2, 86.5, 65.0, 98.3), ("upper", 1, 86.4, 51.7, 98.3), ("upper", 2, 76.2, 58.3, 91.7), ("central", 1, 86.4, 58.3, 98.3), ("central", 2, 67.0, 55.0, 85.0)],
                   "03:00_low_occupancy":  [("door", 1, 96.1, 88.3, 98.3), ("door", 2, 92.2, 78.3, 98.3), ("upper", 1, 95.5, 91.7, 98.3), ("upper", 2, 90.4, 71.7, 98.3), ("central", 1, 95.7, 88.3, 98.3), ("central", 2, 93.7, 85.0, 98.3)]}.items():
    for sh, loc, a, mn, mx in rows: cov.append(dict(time_slot=slot, shelf=sh, gateway_location=loc, avg_pct=a, min_pct=mn, max_pct=mx))
pd.DataFrame(cov).to_csv(f"{OUT}/ble_coverage_article.csv", index=False)
pd.DataFrame({"task": ["Publishing sensor node data", "Sending gateway data", "Data reception from LoRaWAN server", "Data reception using WiFi", "Server message processing", "Server message to gateway using LoRaWAN"],
              "value": [0.17, 10, 16, 1, 114, 1214], "unit": ["min", "min", "min", "min", "ms (max)", "ms (max)"]}).to_csv(f"{OUT}/latency_article.csv", index=False)
pd.DataFrame({"parameter": ["temperature", "temperature", "temperature", "temperature", "humidity"],
              "limit": ["adequate_min", "adequate_max", "critical_min", "critical_max", "critical_max"],
              "value": [2, 8, 0, 25, 60], "unit": ["degC", "degC", "degC", "degC", "%RH"]}).to_csv(f"{OUT}/thresholds_article.csv", index=False)
print("A:", A.shape, "B:", B.shape)
print(A.groupby("sensor_id").ble_received.mean().round(3).to_dict())
print(B.event_label.value_counts().to_dict())
