"""
Dash Dashboard for Real-Time Muse 2 Streams
==========================================

Run cm15.py (or any other muselsl stream script) in a separate terminal to start
sending the LSL streams.  Then launch this file:

    python dash3.py

A browser window will open with five scrolling plots:

1. Raw EEG (TP9, AF7, AF8, TP10)
2. EEG Band Powers (Delta, Theta, Alpha, Beta, Gamma)
3. PPG (PPG1, PPG2, PPG3)
4. ACC (X, Y, Z)
5. GYRO (X, Y, Z)

Each plot continuously updates every 100 ms and shows the last ``MAX_SAMPLES``
data points (~2 s by default).
"""
from __future__ import annotations

import atexit
import sys
from typing import Dict, List

import dash
from dash import dcc, html
from dash.dependencies import Input, Output
import numpy as np
import plotly.graph_objs as go
from pylsl import StreamInlet, resolve_byprop
from scipy.signal import welch

# ===== Configuration ========================================================
MAX_SAMPLES = 500             # Points to keep in the scrolling window
EEG_WINDOW = 256              # Samples used for band-power FFT (1 s @ 256 Hz)
FS = 256                      # Nominal EEG sampling rate
UPDATE_MS = 100               # Dash interval in milliseconds

BANDS = {
    "Delta": (1, 4),
    "Theta": (4, 8),
    "Alpha": (8, 13),
    "Beta": (13, 30),
    "Gamma": (30, 50),
}

STREAM_INFO = {
    "EEG": ["TP9", "AF7", "AF8", "TP10"],
    "PPG": ["PPG1", "PPG2", "PPG3"],
    "ACC": ["X", "Y", "Z"],
    "GYRO": ["X", "Y", "Z"],
}

# ===== Global buffers =======================================================

a_inlets: Dict[str, StreamInlet] = {}
# For each stream-type -> channel name -> list[float]
buffers: Dict[str, Dict[str, List[float]]] = {}
# Timestamps per stream-type
timestamps: Dict[str, List[float]] = {}

# Band-power histories
a_band_times: List[float] = []
band_data: Dict[str, List[float]] = {band: [] for band in BANDS}
# Reference start time for band-power plot
eeg_t0: float | None = None


# ===== Helper functions =====================================================

def init_inlets() -> None:
    """Discover LSL streams and create inlets."""
    missing_required = []
    for stype, chans in STREAM_INFO.items():
        print(f"Looking for {stype} stream…", end="")
        streams = resolve_byprop("type", stype, timeout=4)
        if not streams:
            print(" not found.")
            # EEG is mandatory because band-power plot depends on it
            if stype == "EEG":
                missing_required.append(stype)
            continue
        inlet = StreamInlet(streams[0])
        a_inlets[stype] = inlet
        buffers[stype] = {ch: [] for ch in chans}
        timestamps[stype] = []
        print(" OK.")

    if missing_required:
        raise RuntimeError(f"Required LSL stream(s) not found: {', '.join(missing_required)}")


# Compute absolute band powers (Welch) for the last EEG_WINDOW samples
def compute_band_powers(eeg_buf: Dict[str, List[float]]) -> Dict[str, float] | None:
    # Ensure we have enough data
    if not eeg_buf or len(next(iter(eeg_buf.values()))) < EEG_WINDOW:
        return None

    powers_list: Dict[str, List[float]] = {band: [] for band in BANDS}

    for ch_data in eeg_buf.values():
        data_segment = np.array(ch_data[-EEG_WINDOW:])
        freqs, psd = welch(data_segment, fs=FS, nperseg=EEG_WINDOW)
        for band, (fmin, fmax) in BANDS.items():
            mask = (freqs >= fmin) & (freqs < fmax)
            power = np.trapz(psd[mask], freqs[mask])
            powers_list[band].append(power)

    # Average across channels (absolute power)
    return {band: float(np.mean(vals)) for band, vals in powers_list.items()}


# ===== Dash app =============================================================

app = dash.Dash(__name__)
app.title = "Muse 2 Real-Time Dashboard"

app.layout = html.Div(
    [
        html.H2("Muse 2 Real-Time Dashboard"),
        dcc.Graph(id="graph-eeg"),
        dcc.Graph(id="graph-bands"),
        dcc.Graph(id="graph-ppg"),
        dcc.Graph(id="graph-acc"),
        dcc.Graph(id="graph-gyro"),
        dcc.Interval(id="update-interval", interval=UPDATE_MS, n_intervals=0),
    ],
    style={"maxWidth": "1200px", "margin": "auto"},
)


# ===== Update callback ======================================================

@app.callback(
    [
        Output("graph-eeg", "figure"),
        Output("graph-bands", "figure"),
        Output("graph-ppg", "figure"),
        Output("graph-acc", "figure"),
        Output("graph-gyro", "figure"),
    ],
    [Input("update-interval", "n_intervals")],
)
def update_graphs(_):
    # Pull latest chunks for each inlet
    for stype, inlet in a_inlets.items():
        samples, times = inlet.pull_chunk(max_samples=32)
        if not times:
            continue
        samples_np = np.array(samples).T  # shape: (n_channels, n_samples)

        # Append to buffers
        timestamps[stype].extend(times)
        for i, ch in enumerate(STREAM_INFO[stype]):
            buffers[stype][ch].extend(samples_np[i])

        # Trim to MAX_SAMPLES
        timestamps[stype] = timestamps[stype][-MAX_SAMPLES:]
        for ch in STREAM_INFO[stype]:
            buffers[stype][ch] = buffers[stype][ch][-MAX_SAMPLES:]

    # Prepare Raw EEG figure
    fig_eeg = go.Figure()
    if "EEG" in a_inlets:
        rel_t = np.array(timestamps["EEG"]) - timestamps["EEG"][0] if timestamps["EEG"] else []
        for ch in STREAM_INFO["EEG"]:
            fig_eeg.add_trace(
                go.Scatter(x=rel_t, y=buffers["EEG"][ch], mode="lines", name=ch)
            )
        fig_eeg.update_layout(title="Raw EEG", xaxis_title="Time (s)")

    # Compute band powers
    bp = compute_band_powers(buffers.get("EEG", {}))
    if bp and timestamps.get("EEG"):
        global eeg_t0
        if eeg_t0 is None:
            eeg_t0 = timestamps["EEG"][0]
        t_band = timestamps["EEG"][-1] - eeg_t0
        a_band_times.append(t_band)
        a_band_times[:] = a_band_times[-MAX_SAMPLES:]
        for band in BANDS:
            band_data[band].append(bp[band])
            band_data[band][:] = band_data[band][-MAX_SAMPLES:]

    # Prepare Band-power figure
    fig_band = go.Figure()
    for band in BANDS:
        fig_band.add_trace(
            go.Scatter(x=a_band_times, y=band_data[band], mode="lines", name=band)
        )
    fig_band.update_layout(title="EEG Band Powers", xaxis_title="Time (s)", yaxis_title="Power (uV^2)")

    # PPG figure
    fig_ppg = go.Figure()
    if "PPG" in a_inlets:
        rel_t = np.array(timestamps["PPG"]) - timestamps["PPG"][0] if timestamps["PPG"] else []
        for ch in STREAM_INFO["PPG"]:
            fig_ppg.add_trace(
                go.Scatter(x=rel_t, y=buffers["PPG"][ch], mode="lines", name=ch)
            )
        fig_ppg.update_layout(title="PPG")

    # ACC figure
    fig_acc = go.Figure()
    if "ACC" in a_inlets:
        rel_t = np.array(timestamps["ACC"]) - timestamps["ACC"][0] if timestamps["ACC"] else []
        for ch in STREAM_INFO["ACC"]:
            fig_acc.add_trace(
                go.Scatter(x=rel_t, y=buffers["ACC"][ch], mode="lines", name=ch)
            )
        fig_acc.update_layout(title="ACC")

    # GYRO figure
    fig_gyro = go.Figure()
    if "GYRO" in a_inlets:
        rel_t = np.array(timestamps["GYRO"]) - timestamps["GYRO"][0] if timestamps["GYRO"] else []
        for ch in STREAM_INFO["GYRO"]:
            fig_gyro.add_trace(
                go.Scatter(x=rel_t, y=buffers["GYRO"][ch], mode="lines", name=ch)
            )
        fig_gyro.update_layout(title="GYRO")

    common_layout = dict(xaxis=dict(rangeslider=dict(visible=False), showgrid=True), yaxis=dict(showgrid=True))
    for fig in [fig_eeg, fig_band, fig_ppg, fig_acc, fig_gyro]:
        fig.update_layout(common_layout, margin=dict(l=40, r=20, t=40, b=30))

    return fig_eeg, fig_band, fig_ppg, fig_acc, fig_gyro


# ===== Clean-up =============================================================
@atexit.register
def close_inlets():
    for inlet in a_inlets.values():
        try:
            inlet.close_stream()
        except Exception:
            pass


# ===== Entry-point ==========================================================
if __name__ == "__main__":
    try:
        init_inlets()
    except RuntimeError as err:
        print(err)
        sys.exit(1)

    # Launch Dash server (opens browser automatically if possible)
    app.run(debug=False, host="0.0.0.0", port=8050)

