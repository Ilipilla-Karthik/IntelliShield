# IntelliShield — Live Network Traffic Integration Guide

This guide explains how to connect **live network packet capture** to the IntelliShield dashboard so the system performs continuous, real-time IoT intrusion detection and alerting instead of relying only on uploaded CSV files or simulated feeds.

---

## 1. How IntelliShield Expects Input Data

IntelliShield's inference pipeline in [`dashboard/utils.py`](dashboard/utils.py) (`run_hybrid_prediction`) does **not** take raw packet bytes. It expects a `pandas.DataFrame` containing the **46 aggregated CIC-IoT 2023 flow features** (`FEATURE_COLUMNS`):

- **Flow & Timing**: `flow_duration`, `Header_Length`, `Protocol Type`, `Duration`, `Rate`, `Srate`, `Drate`, `IAT`, `Number`
- **TCP Flags & Counts**: `fin_flag_number`, `syn_flag_number`, `rst_flag_number`, `psh_flag_number`, `ack_flag_number`, `ece_flag_number`, `cwr_flag_number`, `ack_count`, `syn_count`, `fin_count`, `urg_count`, `rst_count`
- **Protocol Indicators (`0` or `1`)**: `HTTP`, `HTTPS`, `DNS`, `Telnet`, `SMTP`, `SSH`, `IRC`, `TCP`, `UDP`, `DHCP`, `ARP`, `ICMP`, `IPv`, `LLC`
- **Packet Size & Statistical Aggregates**: `Tot sum`, `Min`, `Max`, `AVG`, `Std`, `Tot size`, `Magnitue`, `Radius`, `Covariance`, `Variance`, `Weight`

### Model Pipeline
```text
Live Network Interface / Switch SPAN Port
   │
   ▼ (Scapy / PyShark packet capture)
Background Flow Extractor (live_collector.py)
   ├─ Groups packets into sliding windows / flows (e.g. 10 packets or 1–2s)
   ├─ Computes the 46 FEATURE_COLUMNS
   └─ Writes batches to SQLite or rolling JSONL (e.g. data/live_flows.jsonl)
         │
         ▼
IntelliShield Inference (run_hybrid_prediction or Decision Tree / Attention DNN)
   ├─ saved_models/scaler.pkl (StandardScaler)
   ├─ saved_models/encoder.keras (46 → 16 latent features)
   ├─ saved_models/hybrid_model.keras (34-class softmax)
   └─ saved_models/label_encoder.pkl
         │
         ▼
Streamlit Live Monitor Page (@st.fragment(run_every="2s"))
   └─ Displays live KPIs, traffic rate chart, threat alerts & webhook/email notifications
```

---

## 2. Prerequisites

### Windows
1. Install **Npcap** from https://npcap.com/ with **"Install Npcap in WinPcap API-compatible Mode"** checked.
2. Install `scapy` inside the project virtual environment:
   ```powershell
   .\venv\Scripts\pip.exe install scapy
   ```
3. Run your collector terminal **as Administrator** when capturing live packets on network interfaces.

### Linux / Raspberry Pi (IoT Gateway / Edge Node)
1. Install `libpcap` and `scapy`:
   ```bash
   sudo apt-get update && sudo apt-get install -y libpcap-dev
   ./venv/bin/pip install scapy
   ```
2. Grant raw-capture capability or run with `sudo` on the IoT bridge/gateway interface (e.g., `wlan0` or `eth0`).

---

## 3. Critical Requirement: Match `scaler.pkl` Feature Scales

The pre-trained `saved_models/scaler.pkl` (`StandardScaler`) was fitted on the **CIC-IoT 2023** feature extractor's units. Your live feature extractor must match these conventions:

| Feature | Expected Scale / Meaning |
| :--- | :--- |
| `Protocol Type` | IP protocol number (`6` = TCP, `17` = UDP, `1` = ICMP, `47` = GRE) |
| `Duration` | IP TTL (`64`, `128`, `255`, etc.) |
| `IPv`, `LLC` | `1.0` for standard IPv4/Ethernet frames |
| `HTTP`, `HTTPS`, `DNS`, `SSH`, `TCP`, `UDP`, `ICMP`, etc. | Binary `0.0` or `1.0` |
| `IAT` | Scaled inter-arrival / window timestamp metric (`mean ≈ 8.31e7` in training data) |
| `Number` | Window packet count aggregate (`mean ≈ 9.5`) |
| `Weight` | Flow weight (`mean ≈ 141.5`) |
| `Magnitue` | $\sqrt{\text{AVG}_{\text{in}} + \text{AVG}_{\text{out}}}$ (spelled `Magnitue` in CIC-IoT 2023) |

> **Warning:** If your extractor emits `IAT` in seconds (e.g. `0.002`) instead of CIC-IoT 2023's scaled units, `StandardScaler` will treat every flow as out-of-distribution. Calibrate your windowing script against `test_iot_traffic.csv` and `scaler.mean_` before deploying.

---

## 4. Implementation Blueprint

### Step 1: Decoupled Background Collector (`live_collector.py`)
Run packet sniffing in a **separate process** from Streamlit so packet bursts never freeze the UI:

```python
import json
import time
from collections import defaultdict
import numpy as np
from scapy.all import sniff, IP, TCP, UDP, ICMP

# Match FEATURE_COLUMNS order from dashboard/utils.py
FLOW_WINDOW_SIZE = 10
OUTPUT_FILE = "live_flows.jsonl"
flow_buckets = defaultdict(list)

def extract_features(pkts):
    # Compute the 46 CIC-IoT 2023 flow features from packet list `pkts`
    # ... (protocol flags, TCP flag counts, packet length stats, Rate/Srate, IAT)
    pass

def handle_packet(pkt):
    if IP not in pkt:
        return
    proto = pkt[IP].proto
    sport = pkt[TCP].sport if TCP in pkt else (pkt[UDP].sport if UDP in pkt else 0)
    dport = pkt[TCP].dport if TCP in pkt else (pkt[UDP].dport if UDP in pkt else 0)
    key = (pkt[IP].src, pkt[IP].dst, sport, dport, proto)
    flow_buckets[key].append((time.time(), pkt))

    if len(flow_buckets[key]) >= FLOW_WINDOW_SIZE:
        batch = flow_buckets.pop(key)
        feats = extract_features(batch)
        with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(feats) + "\n")

if __name__ == "__main__":
    # Replace iface with your active adapter / SPAN interface
    sniff(prn=handle_packet, store=False)
```

### Step 2: Live Polling in Streamlit (`dashboard/pages/6_Live_Monitor.py`)
Use Streamlit's `@st.fragment(run_every="2s")` so only the live monitor section refreshes every 2 seconds:

```python
import json
import pandas as pd
import streamlit as st
from utils import FEATURE_COLUMNS, run_hybrid_prediction

@st.fragment(run_every="2s")
def render_live_feed():
    # Read newest records from live_flows.jsonl (or SQLite)
    with open("live_flows.jsonl", "r", encoding="utf-8") as f:
        lines = f.readlines()[-50:]
    rows = [json.loads(line) for line in lines]
    df = pd.DataFrame(rows)[FEATURE_COLUMNS]

    result = run_hybrid_prediction(df)
    results_df = result["results_df"]
    st.dataframe(results_df[["Record_ID", "Predicted_Attack", "Confidence_Pct", "Threat_Level"]])

    # Immediate Alerting
    critical = results_df[results_df["Threat_Level"].isin(["CRITICAL", "HIGH"])]
    if not critical.empty:
        st.toast(f"🚨 {len(critical)} high-severity threats detected!", icon="🚨")
```

### Step 3: Performance & Explainability Best Practices
- **Do not run KernelSHAP on every live poll**: `run_hybrid_prediction` takes ~0.5–5 ms/record, whereas `KernelExplainer.shap_values` takes ~5 seconds for 30 records. Run classification continuously and compute SHAP **only on demand** when an analyst selects a flagged alert.
- **Lightweight IoT Deployment**: For resource-constrained edge nodes (e.g., Raspberry Pi), you can swap `hybrid_model.keras` for `saved_models/decision_tree.pkl` (`0.12 ms/sample`, `99.20%` benchmark accuracy) or `saved_models/attention_dnn.keras` (`0.42 ms/sample`, `96.00%` benchmark accuracy).
- **Network Placement**: Running on a single laptop only sees traffic to/from that host. To monitor IoT devices on your LAN, run `live_collector.py` on the IoT router/gateway, an access point bridge, or a managed switch SPAN/mirror port.
- **Alert Notifications**: Hook `CRITICAL` / `HIGH` detections to a webhook (Slack, Discord, Telegram bot) or SMTP alert with cooldown deduplication per `(src_ip, Predicted_Attack)`.

---

## 5. Verification Before Going Live
1. Validate feature extraction offline first by replaying a `.pcap` file (`sniff(offline="capture.pcap", ...)`).
2. Confirm the exported DataFrame columns match `FEATURE_COLUMNS` in [`dashboard/utils.py`](dashboard/utils.py).
3. Test the dashboard pipeline using [`test_iot_traffic.csv`](test_iot_traffic.csv) on the **AI Prediction** page.
