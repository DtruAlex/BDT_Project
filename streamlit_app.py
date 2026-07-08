import streamlit as st
import os
import tempfile
import numpy as np
import mne
import tensorflow as tf
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict

# --- Strict Resource & Memory Safeguards ---
# These must be set before any heavy operations to prevent Streamlit Cloud from crashing
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 
os.environ['TF_XLA_FLAGS'] = '--tf_xla_enable_xla_devices=false'

CH_LABELS = [
    'FP1-F7', 'F7-T7', 'T7-P7', 'P7-O1',
    'FP1-F3', 'F3-C3', 'C3-P3', 'P3-O1',
    'FP2-F4', 'F4-C4', 'C4-P4', 'P4-O2',
    'FP2-F8', 'F8-T8', 'T8-P8', 'P8-O2',
    'FZ-CZ', 'CZ-PZ'
]
WINDOW_SEC = 8
STRIDE_SEC = 4
DOWNSAMPLE_FACTOR = 2

st.set_page_config(
    page_title="CHB-MIT Seizure Detection Portal",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 CHB-MIT Seizure Detection Workspace")
st.markdown("Upload your custom trained Keras model (`.keras` or `.h5`) and an EEG raw data file (`.edf`) to view deep learning inference timelines.")

st.sidebar.header("📁 File Directory Upload")
model_file = st.sidebar.file_uploader("1. Upload Model File (.keras / .h5)", type=["keras", "h5"])
edf_file = st.sidebar.file_uploader("2. Upload EEG Patient File (.edf)", type=["edf"])

# Load model cleanly with Keras native engine
@st.cache_resource
def load_trained_model(model_path):
    try:
        return tf.keras.models.load_model(model_path)
    except Exception as e:
        st.error(f"Error loading model structural layout: {e}")
        return None

# Notebook channel cleaning functions
def clean_ch_name(ch):
    name = ch.upper().replace('EEG ', '').strip()
    parts = name.split('-')
    if len(parts) >= 2:
        return f"{parts[0].strip()}-{parts[1].strip()}"
    return name

# Streamlit-adapted pipeline processing function 
def pipeline_edf_processing(edf_path):
    try:
        raw = mne.io.read_raw_edf(edf_path, preload=True, verbose='ERROR')
    except Exception as e:
        st.error(f"Failed to read EDF structural headers: {e}")
        return None, None, None

    ch_mapping = {}
    seen_counts = defaultdict(int)
    for ch in raw.ch_names:
        new = clean_ch_name(ch)
        seen_counts[new] += 1
        if seen_counts[new] > 1:
            new = f"{new}_dup{seen_counts[new] - 1}"
        ch_mapping[ch] = new

    try:
        raw.rename_channels(ch_mapping)
    except ValueError as e:
        st.error(f"Channel alignment naming mapping failed: {e}")
        return None, None, None

    wanted = [clean_ch_name(c) for c in CH_LABELS]
    missing = [c for c in wanted if c not in raw.ch_names]
    if missing:
        st.error(f"EDF file missing required montage channels: {missing}")
        return None, None, None

    raw.pick(wanted)
    raw.reorder_channels(wanted)

    data = raw.get_data() * 1e6  # Rescale to microvolts as handled inside your training
    sfreq = raw.info['sfreq'] / DOWNSAMPLE_FACTOR
    data = data[:, ::DOWNSAMPLE_FACTOR]
    win_pts = int(WINDOW_SEC * sfreq)
    stride_pts = int(STRIDE_SEC * sfreq)
    n_windows = (data.shape[1] - win_pts) // stride_pts + 1
    
    if n_windows <= 0:
        st.error("Data sequence length is too short for an 8-second window profile.")
        return None, None, None

    # Format exactly to input space shape: (n_windows, 18, 1024, 1)
    X = np.zeros((n_windows, len(wanted), win_pts, 1), dtype=np.float32)
    for i in range(n_windows):
        start = i * stride_pts
        end = start + win_pts
        X[i, :, :, 0] = data[:, start:end]

    return X, n_windows, raw.info['sfreq']

# --- Execution Engine ---
if model_file and edf_file:
    # 1. Open and stream contents into files directly via .read() to minimize memory footprint
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(model_file.name).suffix) as tmp_m:
        tmp_m.write(model_file.read())
        m_path = tmp_m.name

    with tempfile.NamedTemporaryFile(delete=False, suffix=".edf") as tmp_e:
        tmp_e.write(edf_file.read())
        e_path = tmp_e.name

    # Reset pointers to prevent data lingering in cached streams
    model_file.seek(0)
    edf_file.seek(0)

    with st.spinner("Initializing Deep Learning Engine..."):
        cnn_model = load_trained_model(m_path)

    if cnn_model is not None:
        with st.spinner("Decompressing & Filtering Channel Matrix Rows..."):
            X_infer, n_windows, native_sfreq = pipeline_edf_processing(e_path)

        # Drop the heavy .edf temporary file immediately after parsing to save space
        if os.path.exists(e_path):
            os.unlink(e_path)

        if X_infer is not None:
            # Metadata layout cards
            st.subheader("📊 File Diagnostics")
            c1, c2, c3 = st.columns(3)
            c1.metric("Selected Montage Layout", f"{X_infer.shape[1]} Channels")
            c2.metric("Native Sample Rate", f"{native_sfreq} Hz")
            c3.metric("Calculated Tensor Shape", str(list(X_infer.shape)))

            # Inference Run (Lower batch size to prevent OOM errors on CPU)
            with st.spinner("Processing Sliding Window Analytics via CNN..."):
                probabilities = cnn_model.predict(X_infer, batch_size=64, verbose=0).ravel()

            # Instantly clear up memory matrix allocations since predictions are finished
            del X_infer

            st.subheader("🕵️‍♂️ Post-Processing Adjustments")
            col_p1, col_p2 = st.columns(2)
            trigger_threshold = col_p1.slider("Probability Limit (Alpha Threshold)", 0.0, 1.0, 0.50, 0.05)
            min_duration_sec = col_p2.slider("Minimum Cluster Window Filter Length (Seconds)", 5, 60, 20, 5)
            merge_gap_sec = 8  # Fixed value matching notebook architecture

            # Sequence tracking alarms (Step 6 / 7 logic)
            alarms = (probabilities >= trigger_threshold).astype(int)
            raw_events = []
            in_seizure = False
            start_idx = 0

            for i, is_seizure in enumerate(alarms):
                if is_seizure and not in_seizure:
                    in_seizure = True
                    start_idx = i
                elif not is_seizure and in_seizure:
                    in_seizure = False
                    end_idx = i - 1
                    raw_events.append((start_idx * STRIDE_SEC, end_idx * STRIDE_SEC + WINDOW_SEC))

            if in_seizure:
                raw_events.append((start_idx * STRIDE_SEC, len(alarms) * STRIDE_SEC + WINDOW_SEC))

            # Merging algorithms
            detected_events = []
            if raw_events:
                merged = [list(raw_events[0])]
                for start, end in raw_events[1:]:
                    if start - merged[-1][1] <= merge_gap_sec:
                        merged[-1][1] = max(merged[-1][1], end)
                    else:
                        merged.append([start, end])
                
                # Minimum duration constraint threshold drop 
                for start, end in merged:
                    if (end - start) >= min_duration_sec:
                        detected_events.append((start, end))

            # Display Warnings / Normal logs 
            if detected_events:
                st.error(f"🚨 ALARM: {len(detected_events)} Seizure Segment Clusters Detected!")
                for idx, (st_t, en_t) in enumerate(detected_events):
                    st.write(f"👉 **Event {idx+1}**: {st_t:.1f}s to {en_t:.1f}s (Duration: {en_t-st_t:.1f} seconds)")
            else:
                st.success("✅ Patient Diagnostics Status: NORMAL. Continuous baseline patterns observed.")

            # --- Chart Visualization Render ---
            st.subheader("📈 Probability Map Timeline Visualization")
            time_axis = np.arange(len(probabilities)) * STRIDE_SEC + WINDOW_SEC / 2
            
            # Using clean Object-Oriented plotting styles to bypass memory leaks
            fig, ax = plt.subplots(figsize=(15, 4))
            ax.plot(time_axis, probabilities, color='steelblue', linewidth=1.5, label='Seizure Probability Trace')
            ax.axhline(y=trigger_threshold, color='crimson', linestyle='--', linewidth=1.5, label='Decision Limit')
            
            # Highlight intervals 
            for idx, (d_start, d_end) in enumerate(detected_events):
                ax.axvspan(d_start, d_end, alpha=0.25, color='orange', label='Detected Seizure Cluster Zone' if idx == 0 else "")
                
            ax.set_xlim(0, max(time_axis))
            ax.set_ylim(-0.05, 1.05)
            ax.set_xlabel('Time Vectors (Seconds)')
            ax.set_ylabel('CNN Sigmoid Certainty Index')
            ax.grid(True, alpha=0.3)
            ax.legend(loc='upper right')
            st.pyplot(fig)
            plt.close(fig)  # Force garbage disposal of structural elements from memory arrays

    # Clean up model file securely
    if os.path.exists(m_path):
        os.unlink(m_path)
else:
    st.info("👈 Upload your workspace `.keras` / `.h5` structure model file along with a candidate `.edf` signal stream record in the control panel menu.")
