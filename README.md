# QChainMED – Jupyter implementation of the IEEE paper

Author: Eraste HAKIZIMANA, University of Lay Adventists of Kigali (UNILAK), December 2026
Based on: M. Frontera-Bergas et al., "A Multi-Sensor IoT Platform for monitoring medicine storage beyond the hospital," *Internet of Things*, vol. 33, Art. no. 101711, 2025.

## How to run

1. Install Python 3.9+ and run `pip install -r requirements.txt`.
2. Open `QChainMED_Implementation.ipynb` in Jupyter Notebook, JupyterLab, VS Code or Google Colab.
3. Run all cells (**Kernel → Restart & Run All**). It takes about a minute.

In **Google Colab**, upload the whole folder (or the zip, then run `!unzip QChainMED_Jupyter.zip`) so that the `data/` folder sits next to the notebook.

To regenerate the simulated data, run `python generate_dataset.py`. It uses a fixed random seed, so you get exactly the same files.

## Important: what is real and what is simulated

| File | Type | Source |
|---|---|---|
| `sensor_stream_A_mediterranean.csv.gz` | **Simulated** | Built from the article's parameters (like the Son Espases pilot) |
| `sensor_stream_B_warm_rural.csv.gz` | **Simulated** | Second dataset for cross-dataset evaluation: warmer homes, frequent power cuts |
| `incidents_ground_truth.csv` | **Simulated** | The incidents injected into the two streams |
| `message_delivery_week_simulated.csv` | **Simulated** | One week of WiFi vs LoRa message counts |
| `power_profile_article.csv` | **Published** | Article Table 3 (charge drained per task) |
| `ble_coverage_article.csv` | **Published** | Article Tables 4 and 5 (BLE success rates) |
| `latency_article.csv` | **Published** | Article Table 6 (processing times) |
| `thresholds_article.csv` | **Published** | Article Table 2 (temperature and humidity limits) |

The authors did not publish their pilot measurements. Results computed on the simulated streams show how the method works; they are not the authors' measurements.

## Data dictionary – sensor streams

Each stream holds 5 sensors × 7 days × one row every 10 s = 302,400 rows.

| Column | Unit | Meaning |
|---|---|---|
| `timestamp` | date-time | Sample time (every 10 s) |
| `dataset` | text | `A_mediterranean` or `B_warm_rural` |
| `sensor_id` | text | Sensor node ID, e.g. `A-S2` |
| `shelf` | text | Position in the fridge: `door`, `upper`, `central` |
| `temperature_c` | °C | Temperature received at the gateway (empty if the BLE packet was lost) |
| `humidity_rh` | % RH | Relative humidity received (empty if lost) |
| `uv_index` | index | Light/UV level; 0 when the box is dark |
| `accel_peak_g` | g | Peak acceleration of a handling event in this sample (0 = none) |
| `accel_duration_s` | s | Duration of that event (< 1 s = drop, ≥ 1 s = shake) |
| `ble_received` | 0/1 | 1 if the BLE packet reached the gateway |
| `true_temperature_c` | °C | Noise-free true temperature (ground truth, hidden from the gateway) |
| `event_label` | text | `normal`, `door_open`, `sensor_glitch`, `power_cut`, `freeze`, `left_out`, `*_recovery` |

## What the simulation includes

- Thermostat cycling (35–60 min cycles), door openings (7–15 per day) and a small daily drift
- Measurement noise (σ = 0.1 °C) and rare sensor glitches (±8–15 °C single spikes)
- Humidity per sensor (dataset A: three sensors above 70 % RH, as in the article's pilot)
- Handling events: drops and shakes
- BLE packet loss: about 83 % delivery in the afternoon and 95 % at night (dataset A), similar to the article's 81 % and 94 %
- Incidents: power cuts, freezing and a package left out of the fridge

## Link with the IEEE paper

This notebook is the implementation behind the paper *An Energy-Efficient Multi-Sensor IoT Platform Using BLE Sensor Nodes and LoRa/WiFi Edge Gateways for Near Real-Time Monitoring of Thermolabile Medicine Storage in Patients' Homes*. All plots are black and white. Section 12 recreates Figs. 5–8 of the paper and saves them in `figures/`, and it prints the values of Tables V, VI and VIII.

## Notebook contents

0. Setup · 1. Load data · 2. Exploration · 3. Filtering and 10-min summaries (Eq. 1–4) · 4. Drop/shake (Eq. 5) · 5. Alarm logic and states (Eq. 6) · 6. Evaluation vs ground truth and a naive alarm · 7. Ablation study · 8. Battery and memory (Eq. 7–9) · 9. Communications · 10. Cross-dataset evaluation · 11. Summary and export · 12. Paper figures and tables
