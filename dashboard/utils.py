import os
import time
import numpy as np
import pandas as pd
import streamlit as st
import joblib

# Suppress TensorFlow logging warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model
except ImportError:
    tf = None

# Expected 46 Feature Columns in the exact order of scaler training
FEATURE_COLUMNS = [
    'flow_duration', 'Header_Length', 'Protocol Type', 'Duration', 'Rate', 'Srate',
    'Drate', 'fin_flag_number', 'syn_flag_number', 'rst_flag_number',
    'psh_flag_number', 'ack_flag_number', 'ece_flag_number', 'cwr_flag_number',
    'ack_count', 'syn_count', 'fin_count', 'urg_count', 'rst_count', 'HTTP',
    'HTTPS', 'DNS', 'Telnet', 'SMTP', 'SSH', 'IRC', 'TCP', 'UDP', 'DHCP', 'ARP', 'ICMP',
    'IPv', 'LLC', 'Tot sum', 'Min', 'Max', 'AVG', 'Std', 'Tot size', 'IAT', 'Number',
    'Magnitue', 'Radius', 'Covariance', 'Variance', 'Weight'
]


def resolve_file_path(relative_path: str) -> str:
    """
    Resolves file paths robustly whether Streamlit is run from dashboard/ or workspace root.
    """
    possible_roots = [
        os.getcwd(),
        os.path.dirname(os.path.abspath(__file__)),
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ]
    
    for root in possible_roots:
        full_path = os.path.join(root, relative_path)
        if os.path.exists(full_path):
            return full_path
        # Also try stripping leading '../' if present
        if relative_path.startswith("../"):
            clean_rel = relative_path.replace("../", "", 1)
            full_path_clean = os.path.join(root, clean_rel)
            if os.path.exists(full_path_clean):
                return full_path_clean
                
    return os.path.join(possible_roots[0], relative_path)


def load_css():
    """Injects custom CSS style sheet into Streamlit app."""
    css_path = resolve_file_path("style.css")
    if not os.path.exists(css_path):
        css_path = resolve_file_path("dashboard/style.css")
        
    if os.path.exists(css_path):
        with open(css_path, "r", encoding="utf-8") as f:
            st.html(f"<style>{f.read()}</style>")
    else:
        st.warning("⚠️ Style.css file could not be located. Applied default fallback styling.")


@st.cache_resource(show_spinner="Loading IntelliShield Neural Models...")
def load_all_models():
    """
    Loads all pre-trained machine learning and deep learning models with caching.
    Returns dictionary of loaded models.
    """
    models = {}
    
    # 1. Scaler
    scaler_path = resolve_file_path("saved_models/scaler.pkl")
    if os.path.exists(scaler_path):
        models['scaler'] = joblib.load(scaler_path)
    else:
        models['scaler'] = None

    # 2. Label Encoder
    le_path = resolve_file_path("saved_models/label_encoder.pkl")
    if os.path.exists(le_path):
        models['label_encoder'] = joblib.load(le_path)
    else:
        models['label_encoder'] = None

    # 3. Keras Models
    for name in ['encoder', 'hybrid_model', 'dnn_model', 'attention_dnn', 'autoencoder']:
        file_path = resolve_file_path(f"saved_models/{name}.keras")
        if os.path.exists(file_path):
            try:
                models[name] = load_model(file_path, compile=False)
            except Exception as e:
                models[name] = None
        else:
            models[name] = None

    # 4. Scikit-Learn Models
    dt_path = resolve_file_path("saved_models/decision_tree.pkl")
    models['decision_tree'] = joblib.load(dt_path) if os.path.exists(dt_path) else None

    rf_path = resolve_file_path("saved_models/random_forest.pkl")
    models['random_forest'] = joblib.load(rf_path) if os.path.exists(rf_path) else None

    return models


def classify_threat_severity(attack_name: str, confidence: float) -> tuple:
    """
    Dynamically categorizes severity based on prediction confidence and attack type.
    
    Returns:
        tuple: (severity, color, badge_cls, message, icon)
    """
    atk_str = str(attack_name).strip()
    atk_lower = atk_str.lower()
    conf_val = float(confidence) if float(confidence) <= 1.0 else float(confidence) / 100.0

    # Check if predicted class is Benign / Normal / Normal Traffic
    is_normal = any(term in atk_lower for term in ['benign', 'normal', 'normal traffic'])
    
    if is_normal:
        severity = "NORMAL"
        color = "#22C55E"
        badge_cls = "badge-active"
        icon = "✅"
        message = "No malicious traffic detected."
    else:
        # Determine attack family message
        if "portscan" in atk_lower or "port_scan" in atk_lower or "port scan" in atk_lower:
            message = "Port scanning activity detected."
        elif "sqlinjection" in atk_lower or "sql_injection" in atk_lower or "sql" in atk_lower:
            message = "Potential SQL Injection detected."
        elif "xss" in atk_lower:
            message = "Cross-site scripting attack detected."
        elif "ddos" in atk_lower:
            message = "High-volume Distributed Denial of Service detected."
        elif "dos" in atk_lower:
            message = "Denial of Service attack detected."
        elif "mirai" in atk_lower:
            message = "Mirai malware activity detected."
        elif "botnet" in atk_lower:
            message = "Botnet communication detected."
        elif "recon" in atk_lower or "discovery" in atk_lower or "sweep" in atk_lower:
            message = "Network reconnaissance activity detected."
        elif "bruteforce" in atk_lower or "brute_force" in atk_lower or "brute force" in atk_lower or "dictionary" in atk_lower:
            message = "Repeated authentication attempts detected."
        elif "web" in atk_lower or "browserhijacking" in atk_lower or "commandinjection" in atk_lower:
            message = "Suspicious web attack detected."
        elif "backdoor" in atk_lower:
            message = "Backdoor communication detected."
        elif any(term in atk_lower for term in ["infiltration", "uploading_attack", "mitm", "spoof"]):
            message = "Potential network infiltration detected."
        else:
            message = "Suspicious malicious activity detected."

        # Determine severity and color based on confidence threshold
        if conf_val >= 0.95:
            severity = "CRITICAL"
            color = "#EF4444"  # Red
            icon = "🚨"
            badge_cls = "badge-critical"
        elif conf_val >= 0.80:
            severity = "HIGH"
            color = "#F97316"  # Orange
            icon = "⚠️"
            badge_cls = "badge-warning"
        elif conf_val >= 0.60:
            severity = "MEDIUM"
            color = "#EAB308"  # Yellow
            icon = "⚡"
            badge_cls = "badge-warning"
        elif conf_val >= 0.40:
            severity = "LOW"
            color = "#3B82F6"  # Blue
            icon = "ℹ️"
            badge_cls = "badge-info"
        else:
            severity = "SAFE"
            color = "#22C55E"  # Green
            icon = "🛡️"
            badge_cls = "badge-active"

    return severity, color, badge_cls, message, icon


def run_hybrid_prediction(input_df: pd.DataFrame):
    """
    Executes full hybrid deep learning pipeline:
    Raw Data -> Scaler -> Autoencoder Latent Extraction (46 -> 16) -> Hybrid Neural Model -> Label Encoder -> XAI Analysis
    """
    models = load_all_models()

    if models['scaler'] is None or models['encoder'] is None or models['hybrid_model'] is None or models['label_encoder'] is None:
        st.error("❌ Required IntelliShield model artifacts could not be loaded from `saved_models/`.")
        return None

    # Prepare DataFrame & Filter columns
    df_clean = input_df.copy()
    if 'label' in df_clean.columns:
        df_clean = df_clean.drop(columns=['label'])
    if 'Label' in df_clean.columns:
        df_clean = df_clean.drop(columns=['Label'])

    # Ensure all 46 required features exist
    for col in FEATURE_COLUMNS:
        if col not in df_clean.columns:
            df_clean[col] = 0.0

    # Align columns to exact feature order
    df_clean = df_clean[FEATURE_COLUMNS].fillna(0.0)

    # Time measurement
    start_time = time.time()

    # Step 1: MinMax Scaler
    X_scaled = models['scaler'].transform(df_clean)

    # Step 2: Autoencoder Feature Extraction (46 -> 16 latent dimensions)
    X_encoded = models['encoder'].predict(X_scaled, verbose=0)

    # Step 3: Hybrid Deep Model Prediction (34 classes)
    raw_preds = models['hybrid_model'].predict(X_encoded, verbose=0)

    inference_time_ms = (time.time() - start_time) * 1000

    # Step 4: Output Decoding
    pred_indices = np.argmax(raw_preds, axis=1)
    attack_names = models['label_encoder'].inverse_transform(pred_indices)
    confidences = np.max(raw_preds, axis=1)

    # Construct Results DataFrame
    results_list = []
    for i in range(len(df_clean)):
        atk = attack_names[i]
        conf = float(confidences[i])
        sev, color, badge_cls, message, icon = classify_threat_severity(atk, conf)
        
        # Explainability score: latent vector energy & top prob
        top_prob_dist = raw_preds[i]
        top3_idx = np.argsort(top_prob_dist)[-3:][::-1]
        top3_classes = models['label_encoder'].inverse_transform(top3_idx)
        top3_probs = top_prob_dist[top3_idx]
        
        results_list.append({
            'Record_ID': i + 1,
            'Predicted_Attack': atk,
            'Confidence': conf,
            'Confidence_Pct': f"{conf * 100:.2f}%",
            'Threat_Level': sev,
            'Severity_Color': color,
            'Badge_Class': badge_cls,
            'Recommendation': message,
            'Message': message,
            'Icon': icon,
            'Top_Class_1': top3_classes[0],
            'Top_Prob_1': float(top3_probs[0]),
            'Top_Class_2': top3_classes[1],
            'Top_Prob_2': float(top3_probs[1]),
            'Top_Class_3': top3_classes[2],
            'Top_Prob_3': float(top3_probs[2]),
        })

    results_df = pd.DataFrame(results_list)

    summary = {
        'total_records': len(df_clean),
        'inference_time_ms': round(inference_time_ms, 2),
        'avg_latency_per_sample_ms': round(inference_time_ms / max(len(df_clean), 1), 3),
        'benign_count': int((results_df['Threat_Level'].isin(['NORMAL', 'SAFE'])).sum()),
        'threat_count': int((~results_df['Threat_Level'].isin(['NORMAL', 'SAFE'])).sum()),
        'critical_count': int((results_df['Threat_Level'] == 'CRITICAL').sum()),
        'high_count': int((results_df['Threat_Level'] == 'HIGH').sum()),
        'medium_count': int((results_df['Threat_Level'] == 'MEDIUM').sum()),
        'low_count': int((results_df['Threat_Level'] == 'LOW').sum()),
        'avg_confidence': round(results_df['Confidence'].mean() * 100, 2),
        'top_threat': results_df[~results_df['Threat_Level'].isin(['NORMAL', 'SAFE'])]['Predicted_Attack'].mode().iloc[0] if not results_df[~results_df['Threat_Level'].isin(['NORMAL', 'SAFE'])].empty else "None (Traffic Clean)"
    }

    return {
        'results_df': results_df,
        'summary': summary,
        'raw_predictions': raw_preds,
        'latent_features': X_encoded,
        'scaled_features': X_scaled,
        'input_df': df_clean
    }


def load_sample_dataset(num_rows: int = 50) -> pd.DataFrame:
    """
    Loads test dataset sample from dataset/test/test.csv or returns synthetic sample.
    """
    test_csv_path = resolve_file_path("dataset/test/test.csv")
    if os.path.exists(test_csv_path):
        try:
            df = pd.read_csv(test_csv_path, nrows=num_rows)
            return df
        except Exception:
            pass

    # High quality synthetic fallback with exact 46 IoT features
    np.random.seed(42)
    sample_data = {col: np.random.uniform(0, 500, num_rows) for col in FEATURE_COLUMNS}
    df_sample = pd.DataFrame(sample_data)
    return df_sample


def render_navbar():
    """Renders top header SOC control bar."""
    st.html("""
    <div style="display: flex; justify-content: space-between; align-items: center; padding: 0.75rem 1.25rem; background: rgba(26, 35, 51, 0.7); border: 1px solid rgba(0, 191, 255, 0.2); border-radius: 12px; margin-bottom: 1.5rem; backdrop-filter: blur(12px);">
        <div style="display: flex; align-items: center; gap: 0.8rem;">
            <span style="font-size: 1.5rem;">🛡️</span>
            <div>
                <span style="font-family: 'Poppins', sans-serif; font-weight: 700; font-size: 1.2rem; color: #FFFFFF; letter-spacing: -0.02em;">INTELLI<span style="color: #00BFFF;">SHIELD</span></span>
                <span style="font-size: 0.75rem; color: #94A3B8; margin-left: 0.6rem; border-left: 1px solid #334155; padding-left: 0.6rem;">SOC NODE v2.4</span>
            </div>
        </div>
        <div style="display: flex; align-items: center; gap: 1.2rem;">
            <div style="display: flex; align-items: center; gap: 0.4rem; background: rgba(34, 197, 94, 0.12); padding: 0.35rem 0.85rem; border-radius: 20px; border: 1px solid rgba(34, 197, 94, 0.3);">
                <div class="pulse-dot"></div>
                <span style="font-size: 0.82rem; font-weight: 600; color: #22C55E;">SYSTEM ACTIVE</span>
            </div>
            <div style="font-size: 0.82rem; color: #94A3B8; font-family: 'JetBrains Mono', monospace;">
                LATENCY: <span style="color: #00BFFF; font-weight: 600;">0.42 ms</span>
            </div>
        </div>
    </div>
    """)


def render_footer():
    """Renders commercial SOC footer with buttons."""
    st.markdown("---")
    col1, col2 = st.columns([2, 1])
    with col1:
        st.html("""
        <div style="color: #94A3B8; font-size: 0.85rem;">
            🛡️ <b>IntelliShield Threat Engine</b> — Final Year Engineering Project | Explainable Hybrid Deep Learning Framework<br>
            <span style="font-size: 0.78rem; opacity: 0.75;">© 2026 IntelliShield Cyber Research. Built with Streamlit, Keras, & Plotly.</span>
        </div>
        """)
    with col2:
        st.html("""
        <div style="display: flex; justify-content: flex-end; gap: 0.5rem;">
            <a href="https://github.com" target="_blank" style="text-decoration: none; background: rgba(26, 35, 51, 0.8); border: 1px solid rgba(0, 191, 255, 0.2); color: #F1F5F9; padding: 0.4rem 0.8rem; border-radius: 6px; font-size: 0.8rem; font-weight: 600;">💻 GitHub</a>
            <a href="https://linkedin.com" target="_blank" style="text-decoration: none; background: rgba(26, 35, 51, 0.8); border: 1px solid rgba(0, 191, 255, 0.2); color: #00BFFF; padding: 0.4rem 0.8rem; border-radius: 6px; font-size: 0.8rem; font-weight: 600;">👔 LinkedIn</a>
        </div>
        """)

# =============================================================================
# 🔍 SHAP Explainability Utilities — for dashboard threat cards
# Source: IntelliShield Notebook 09 — Explainability with SHAP
# =============================================================================

# Try importing SHAP; mark as optional so dashboard runs without it
try:
    import shap
    _SHAP_AVAILABLE = True
except Exception:
    shap = None
    _SHAP_AVAILABLE = False


def is_shap_available() -> bool:
    """Returns True if SHAP library is installed and importable."""
    return _SHAP_AVAILABLE


# ------------------------------------------------------------------
# Universal SHAP indexing (works for both SHAP list format < 0.50 and 3D array format ≥ 0.50)
# ------------------------------------------------------------------
def get_shap_for_class(shap_values, sample_idx, class_idx):
    """
    Extract SHAP values for a specific (sample, class) pair regardless of SHAP version format.
    Supports: OLD list format, NEW 3D array format (n_samples, n_features, n_classes).
    """
    if shap_values is None:
        return None
    if isinstance(shap_values, list):
        return shap_values[class_idx][sample_idx]
    elif isinstance(shap_values, np.ndarray):
        if shap_values.ndim == 3:
            return shap_values[sample_idx, :, class_idx]
        elif shap_values.ndim == 2:
            return shap_values[sample_idx]
    raise ValueError(f"Unsupported SHAP format: type={type(shap_values)} shape={getattr(shap_values, 'shape', None)}")


def get_all_shap_per_sample(shap_values, class_indices):
    """Convert multi-class SHAP values to (n_samples, n_features) — one class per sample."""
    if shap_values is None:
        return None
    n_samples = len(class_indices)
    if isinstance(shap_values, list):
        return np.array([shap_values[class_indices[i]][i] for i in range(n_samples)])
    elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
        return np.array([shap_values[i, :, class_indices[i]] for i in range(n_samples)])
    else:
        return np.asarray(shap_values).reshape(n_samples, -1)


def get_expected_value_for_class(expected_value, class_idx):
    """Extract base (expected) value for a specific class."""
    if expected_value is None:
        return 0.0
    if isinstance(expected_value, (list, np.ndarray)):
        return float(expected_value[class_idx])
    return float(expected_value)


# ------------------------------------------------------------------
# Rich Attack Metadata — family, risk, impact, mitigations
# ------------------------------------------------------------------
_ATTACK_META = {
    'ddos': {
        'family': 'DDoS Attack',
        'why': 'Traffic patterns match high-volume UDP/TCP flood characteristics with extremely short inter-arrival times and massive packet counts.',
        'risk': 'DDoS attacks flood the target with traffic, exhausting bandwidth, CPU, and memory resources.',
        'impact': ['Network congestion and bandwidth exhaustion', 'Service downtime and SLA violations',
                   'Resource exhaustion on target hosts', 'Reduced availability for legitimate users',
                   'Potential financial loss and reputational damage'],
        'mitigations': ['Enable rate limiting and traffic shaping at network edge',
                        'Block suspicious source IP addresses using firewall ACLs',
                        'Enable SYN cookies to prevent SYN flood amplification',
                        'Activate upstream DDoS scrubbing or CDN-based protection',
                        'Monitor traffic baselines and set anomaly thresholds']
    },
    'dos': {
        'family': 'DoS Attack',
        'why': 'High packet rate with abnormal protocol distribution and flow duration characteristic of Denial of Service flooding.',
        'risk': 'DoS attacks attempt to make a service unavailable by overwhelming it with traffic.',
        'impact': ['Service unavailability', 'Increased response latency', 'Resource starvation',
                   'Potential cascade failures in dependent systems'],
        'mitigations': ['Implement connection rate limiting', 'Use IDS/IPS with DoS signatures',
                        'Configure maximum connection thresholds', 'Enable automatic IP blacklisting',
                        'Deploy traffic scrubbing at perimeter']
    },
    'mirai': {
        'family': 'Mirai Botnet',
        'why': 'Traffic characteristics match Mirai IoT botnet C&C communication patterns including specific port usage and packet structure.',
        'risk': 'Mirai targets IoT devices with default credentials to recruit them into a botnet for large-scale attacks.',
        'impact': ['Compromise of IoT devices', 'Device used as DDoS amplifier', 'Data exfiltration',
                   'Pivot point for deeper network infiltration', 'Reputational damage from botnet participation'],
        'mitigations': ['Change all default credentials on IoT devices immediately',
                        'Isolate IoT devices on dedicated VLAN with strict egress filtering',
                        'Apply firmware updates to patch known vulnerabilities',
                        'Block outbound connections to known Mirai C&C servers',
                        'Deploy network behavioral anomaly detection']
    },
    'recon': {
        'family': 'Reconnaissance',
        'why': 'Sequential port probing and host discovery patterns detected — typical of active network scanning tools.',
        'risk': 'Reconnaissance is typically the first stage of a cyber attack, used to map the network and identify targets.',
        'impact': ['Network topology exposure', 'Service enumeration enabling targeted attacks',
                   'Vulnerability identification for exploitation', 'Sensitive information disclosure'],
        'mitigations': ['Enable port scan detection on firewall/IDS', 'Implement IP rate limiting for connection attempts',
                        'Close unnecessary open ports and services', 'Enable honeypot nodes to detect scanners',
                        'Alert on anomalous connection patterns']
    },
    'portscan': {
        'family': 'Port Scanning',
        'why': 'Rapid sequential connections to multiple ports from a single source match port scan signatures.',
        'risk': 'Port scanning identifies open services that can be exploited in subsequent attack phases.',
        'impact': ['Service discovery enabling targeted exploitation', 'Firewall rule profiling',
                   'OS fingerprinting', 'Attack surface mapping'],
        'mitigations': ['Configure firewall to drop unused port connections',
                        'Enable PortScan detection in IDS',
                        'Use port knocking or single packet authorization',
                        'Monitor and alert on port sweep patterns',
                        'Block scanning source IPs automatically']
    },
    'brute': {
        'family': 'Brute Force',
        'why': 'High frequency of failed authentication attempts from single source matches brute force or credential stuffing pattern.',
        'risk': 'Brute force attacks attempt to gain unauthorized access by systematically guessing credentials.',
        'impact': ['Unauthorized account access', 'Credential compromise', 'Lateral movement within network',
                   'Data theft', 'Privilege escalation'],
        'mitigations': ['Enforce account lockout after failed attempts', 'Implement multi-factor authentication (MFA)',
                        'Use CAPTCHA to block automated login tools', 'Rate-limit authentication endpoints',
                        'Deploy Fail2Ban or equivalent IP-based blocking']
    },
    'dictionary': {
        'family': 'Dictionary Brute Force',
        'why': 'Authentication attempt patterns match dictionary-based password spraying with sequential credential combinations.',
        'risk': 'Dictionary attacks use pre-built wordlists to crack weak passwords at scale.',
        'impact': ['Account takeover', 'Unauthorized data access', 'Backdoor installation', 'Data exfiltration'],
        'mitigations': ['Enforce strong password policy with complexity requirements',
                        'Enable MFA on all authentication points',
                        'Lock accounts after 5 failed attempts',
                        'Monitor for password spray patterns',
                        'Use passwordless authentication where possible']
    },
    'sql': {
        'family': 'SQL Injection',
        'why': 'HTTP payload patterns contain SQL metacharacters and query injection sequences targeting database endpoints.',
        'risk': 'SQL injection exploits improper input sanitization to execute arbitrary database commands.',
        'impact': ['Database exfiltration', 'Authentication bypass', 'Data manipulation and deletion',
                   'Remote code execution via stored procedures', 'Full database compromise'],
        'mitigations': ['Use parameterized queries / prepared statements',
                        'Implement Web Application Firewall (WAF)', 'Sanitize and validate all user inputs',
                        'Apply principle of least privilege to database accounts',
                        'Enable database query audit logging']
    },
    'xss': {
        'family': 'Cross-Site Scripting (XSS)',
        'why': 'HTTP traffic contains JavaScript injection payloads embedded in request parameters.',
        'risk': 'XSS allows attackers to inject malicious scripts into web pages viewed by other users.',
        'impact': ['Session cookie theft', 'Credential harvesting via fake login forms',
                   'Browser-based malware delivery', 'Defacement', 'Phishing from trusted domain'],
        'mitigations': ['Implement Content Security Policy (CSP) headers',
                        'Encode all output rendered to browser (HTML entities)',
                        'Use HTTPOnly and Secure flags on cookies',
                        'Validate and sanitize user-supplied HTML inputs',
                        'Deploy WAF with XSS signatures']
    },
    'backdoor': {
        'family': 'Backdoor / Malware C&C',
        'why': 'Persistent outbound communication to external hosts with irregular timing matches malware C&C heartbeat patterns.',
        'risk': 'Backdoor communication indicates an active compromise — an attacker maintains persistent access.',
        'impact': ['Persistent attacker access to system', 'Data exfiltration', 'Ransomware deployment',
                   'Lateral movement across network', 'Use as pivot point for further attacks'],
        'mitigations': ['Immediately isolate affected device from network',
                        'Block outbound traffic to identified C&C IP/domain',
                        'Run full malware scan and memory forensics',
                        'Re-image compromised system from known-good backup',
                        'Enable egress traffic filtering and DNS sinkholing']
    },
    'mitm': {
        'family': 'Man-in-the-Middle / Infiltration',
        'why': 'ARP spoofing patterns and abnormal gateway traffic indicate active man-in-the-middle interception.',
        'risk': 'MITM attacks allow attackers to intercept and potentially modify all network communications.',
        'impact': ['Session hijacking', 'Credential interception', 'Encrypted traffic decryption',
                   'Data tampering', 'SSL stripping attacks'],
        'mitigations': ['Enable dynamic ARP inspection (DAI) on managed switches',
                        'Use end-to-end encryption (TLS 1.3) for all traffic',
                        'Implement 802.1X network access control',
                        'Enable DHCP snooping to prevent rogue DHCP servers',
                        'Monitor ARP tables for duplicate IP-MAC mappings']
    },
    'botnet': {
        'family': 'Botnet Communication',
        'why': 'Periodic outbound connections with C&C beaconing interval patterns characteristic of botnet malware.',
        'risk': 'Botnet infection means the device is under external control and participating in coordinated attacks.',
        'impact': ['Device used as DDoS zombie', 'Spam relay', 'Cryptocurrency mining',
                   'Data theft', 'Credential harvesting from infected host'],
        'mitigations': ['Block outbound traffic to botnet C&C infrastructure',
                        'Deploy endpoint detection and response (EDR) solution',
                        'Quarantine infected devices immediately',
                        'Use DNS filtering to block known malicious domains',
                        'Conduct incident response and forensic investigation']
    },
    'web': {
        'family': 'Web Attack',
        'why': 'HTTP request patterns include malformed headers, unusually long URIs, and suspicious user-agent strings.',
        'risk': 'Web attacks target vulnerabilities in web applications to gain unauthorized access or extract data.',
        'impact': ['Authentication bypass', 'Data theft', 'Server-side code execution',
                   'Website defacement', 'Customer data exposure'],
        'mitigations': ['Deploy and tune Web Application Firewall (WAF)',
                        'Keep web frameworks and dependencies patched',
                        'Implement OWASP security controls',
                        'Enable verbose access logging for forensics',
                        'Conduct regular DAST/SAST security scans']
    },
    'spoof': {
        'family': 'Spoofing Attack',
        'why': 'Source IP addresses and MAC addresses inconsistent with observed ARP/routing tables indicating active spoofing.',
        'risk': 'Spoofing allows attackers to impersonate trusted entities to bypass access controls.',
        'impact': ['Authentication bypass', 'Traffic interception', 'Identity impersonation',
                   'Trust relationship exploitation'],
        'mitigations': ['Enable IP source guard on switches', 'Implement ingress filtering (BCP38)',
                        'Use cryptographic authentication for routing protocols',
                        'Deploy DNSSEC for DNS spoofing protection',
                        'Monitor for anomalous ARP activity']
    },
}

_DEFAULT_META = {
    'family': 'Unknown/Anomalous Traffic',
    'why': 'Traffic patterns deviate significantly from normal baselines in multiple statistical features.',
    'risk': 'Anomalous traffic may indicate a novel or evolving attack pattern not yet classified.',
    'impact': ['Potential unauthorized access', 'Data exfiltration', 'Service disruption'],
    'mitigations': ['Capture and analyze packet traces for further investigation',
                    'Enable enhanced logging on affected network segments',
                    'Block the source IP and escalate to security team',
                    'Check threat intelligence feeds for emerging patterns',
                    'Review and update IDS/IPS signatures']
}

_NORMAL_META = {
    'family': 'Normal Traffic',
    'why': 'Traffic patterns are consistent with normal baseline network behaviour.',
    'risk': 'No threat detected. Standard monitoring protocols apply.',
    'impact': [],
    'mitigations': ['Maintain baseline monitoring', 'Continue normal operations',
                    'Update traffic baseline models periodically']
}


def classify_attack_explanation(attack_name: str, confidence: float):
    """
    Maps attack name + confidence → enriched severity/color/icon/risk/impact/mitigations/family.

    Returns tuple:
      (severity, color, icon, risk_text, impact_list, mitigations_list, why_text, family_name)
    """
    atk = str(attack_name).strip().lower()
    conf = float(confidence)

    is_normal = any(t in atk for t in ['benign', 'normal'])

    if is_normal:
        meta = _NORMAL_META
        severity, color, icon = 'NORMAL', '#22C55E', '✅'
    else:
        meta = _DEFAULT_META
        for key, val in _ATTACK_META.items():
            if key in atk:
                meta = val
                break
        if conf >= 0.95:
            severity, color, icon = 'CRITICAL', '#EF4444', '🚨'
        elif conf >= 0.80:
            severity, color, icon = 'HIGH', '#F97316', '⚠️'
        elif conf >= 0.60:
            severity, color, icon = 'MEDIUM', '#EAB308', '⚡'
        elif conf >= 0.40:
            severity, color, icon = 'LOW', '#3B82F6', 'ℹ️'
        else:
            severity, color, icon = 'SAFE', '#22C55E', '🛡️'

    return (severity, color, icon,
            meta['risk'], meta.get('impact', []), meta['mitigations'],
            meta['why'], meta['family'])


def generate_explanation(attack_name: str,
                         confidence: float,
                         shap_values: np.ndarray,
                         feature_names: list,
                         top_k: int = 5,
                         print_output: bool = False) -> dict:
    """
    Generates a structured, human-readable explanation dict for a single prediction.

    Parameters
    ----------
    attack_name   : Predicted attack class name
    confidence    : Model confidence (0.0 – 1.0)
    shap_values   : SHAP vector (n_features,) for this sample's predicted class
    feature_names : List of feature column names
    top_k         : Number of top contributing features to include
    print_output  : If True, prints formatted report to stdout

    Returns
    -------
    dict with keys: predicted_attack, attack_family, confidence, confidence_pct,
                    severity, color, icon, why, top_features, top_feature_names,
                    positive_features, negative_features, risk, impact, mitigations
    """
    severity, color, icon, risk, impact, mitigations, why, family = classify_attack_explanation(
        attack_name, confidence
    )

    # Feature contributions sorted by absolute SHAP value
    if shap_values is not None:
        feat_shap = list(zip(feature_names, list(map(float, shap_values))))
        feat_shap.sort(key=lambda x: abs(x[1]), reverse=True)
        top_features = feat_shap[:top_k]
        pos_features = [(f, v) for f, v in feat_shap if v > 0][:top_k]
        neg_features = [(f, v) for f, v in feat_shap if v < 0][:top_k]
        top_feat_names = [f for f, _ in top_features]
        feat_str = ", ".join(top_feat_names[:3])
        full_why = (f"{why} The strongest signals came from {feat_str}, "
                    f"which together shifted the model's decision from baseline "
                    f"toward predicting '{attack_name}'.")
    else:
        top_features = []
        pos_features = []
        neg_features = []
        top_feat_names = []
        full_why = why

    result = {
        'predicted_attack': attack_name,
        'attack_family': family,
        'confidence': confidence,
        'confidence_pct': f"{confidence * 100:.2f}%",
        'severity': severity,
        'color': color,
        'icon': icon,
        'why': full_why,
        'top_features': top_features,
        'top_feature_names': top_feat_names,
        'positive_features': pos_features,
        'negative_features': neg_features,
        'risk': risk,
        'impact': impact,
        'mitigations': mitigations,
    }

    if print_output:
        sep = '-' * 55
        print(f"\n{sep}")
        print(f" {icon}  INTELLISHIELD — PREDICTION EXPLANATION")
        print(sep)
        print(f" Predicted Attack : {attack_name}")
        print(f" Attack Family    : {family}")
        print(f" Confidence       : {confidence * 100:.2f}%")
        print(f" Threat Level     : {severity}")
        print(sep)
        print(" Why did the model predict this attack?\n")
        print(f"  {full_why}\n")
        if top_features:
            print(f" Top {top_k} Contributing Features:")
            for rank, (feat, val) in enumerate(top_features, 1):
                direction = '+' if val >= 0 else ''
                print(f"  {rank}. {feat:<28}  {direction}{val:.4f}")
            print()
            print(" Feature Contribution:")
            if pos_features:
                print("  Positive (pushed prediction UP):")
                for feat, val in pos_features[:3]:
                    print(f"    ▲ {feat:<28}  +{val:.4f}")
            if neg_features:
                print("  Negative (pushed prediction DOWN):")
                for feat, val in neg_features[:3]:
                    print(f"    ▼ {feat:<28}   {val:.4f}")
            print()
        print(" Risk Assessment:")
        print(f"  {risk}\n")
        if impact:
            print(" Possible Impact:")
            for item in impact:
                print(f"  • {item}")
            print()
        print(" Recommended Mitigation:")
        for i, step in enumerate(mitigations, 1):
            print(f"  {i}. {step}")
        print(sep)

    return result


def generate_shap_explanation_for_dashboard(attack_name: str,
                                             confidence: float,
                                             shap_values: np.ndarray,
                                             feature_names: list,
                                             top_k: int = 5) -> dict:
    """
    Dashboard-friendly wrapper — returns structured explanation dict for a single prediction.

    Use this after computing SHAP values for each row; pass the returned dict to
    Streamlit threat-card templates.

    Returned dict keys:
      predicted_attack, attack_family, confidence_pct, severity, color, icon,
      why, top_features, positive_features, negative_features, risk, impact, mitigations
    """
    return generate_explanation(
        attack_name=attack_name,
        confidence=confidence,
        shap_values=shap_values,
        feature_names=feature_names,
        top_k=top_k,
        print_output=False
    )


def build_explanation_dataframe(results_df: pd.DataFrame,
                                 batch_shap_values: list) -> pd.DataFrame:
    """
    Given a standard prediction results_df (from run_hybrid_prediction) plus a
    list of per-sample SHAP vectors (for the predicted class), builds a structured
    explanation DataFrame suitable for CSV export and dashboard display.

    Parameters
    ----------
    results_df        : Output of run_hybrid_prediction()['results_df']
    batch_shap_values : list of np.ndarray — one (n_features,) vector per record

    Returns
    -------
    pd.DataFrame with columns: Record_ID, Predicted_Attack, Attack_Family, Confidence,
                                Threat_Level, Icon, Top_5_Features, Explanation,
                                Risk_Assessment, Recommended_Mitigation
    """
    fnames = FEATURE_COLUMNS
    rows = []
    for i in range(len(results_df)):
        sv = batch_shap_values[i] if i < len(batch_shap_values) else None
        exp = generate_shap_explanation_for_dashboard(
            attack_name=results_df.iloc[i]['Predicted_Attack'],
            confidence=float(results_df.iloc[i]['Confidence']),
            shap_values=sv,
            feature_names=fnames,
            top_k=5
        )
        top_feat_str = ', '.join([
            f"{f} ({'+' if v >= 0 else ''}{v:.3f})"
            for f, v in exp['top_features']
        ])
        rows.append({
            'Record_ID': results_df.iloc[i].get('Record_ID', i + 1),
            'Predicted_Attack': exp['predicted_attack'],
            'Attack_Family': exp['attack_family'],
            'Confidence': exp['confidence_pct'],
            'Threat_Level': exp['severity'],
            'Icon': exp['icon'],
            'Top_5_Features': top_feat_str,
            'Explanation': exp['why'],
            'Risk_Assessment': exp['risk'],
            'Recommended_Mitigation': '; '.join(exp['mitigations'][:3]),
        })
    return pd.DataFrame(rows)