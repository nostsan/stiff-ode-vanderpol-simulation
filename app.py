import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from scipy.integrate import solve_ivp

st.set_page_config(page_title="Simulator Stiff ODE — Van der Pol", layout="wide")

st.title("Simulator Sistem Kaku (Stiff ODEs) — Van der Pol Oscillator")
st.caption("Rian Surya | NIM: 301240058 | Kelas 5c | Praktikum Pemodelan dan Simulasi (Modul 11 / TA-10)")

def system_model(t, y, mu):
    y1, y2 = y
    return [y2, mu * (1.0 - y1**2) * y2 - y1]

def euler_explicit(t_span, y0, h, mu):
    n_steps = int((t_span[1] - t_span[0]) / h)
    t = np.zeros(n_steps + 1)
    y = np.zeros((2, n_steps + 1))
    t[0], y[:, 0] = t_span[0], y0
    for i in range(n_steps):
        dy = np.array(system_model(t[i], y[:, i], mu), dtype=float)
        y_next = y[:, i] + h * dy
        if not np.all(np.isfinite(y_next)) or np.max(np.abs(y_next)) > 1e10:
            return t[:i+1], y[:, :i+1], i + 1, False, f"Overflow/NaN pada t={t[i]+h:.4f} (langkah ke-{i+1})"
        t[i+1], y[:, i+1] = t[i] + h, y_next
    return t, y, n_steps, True, "Berhasil"

st.sidebar.header("Parameter Simulasi")
mu = st.sidebar.slider("Parameter Kekakuan (μ)", min_value=1.0, max_value=1000.0, value=1000.0, step=1.0)
t_end = st.sidebar.number_input("Durasi Simulasi (t_end)", min_value=10, max_value=3000, value=3000, step=50)
h_euler = st.sidebar.number_input("Step size Euler Manual (h)", min_value=0.0001, max_value=0.1, value=0.01, format="%.4f")
solver_choice = st.sidebar.selectbox("Pilih Stiff Solver (SciPy)", ["Radau", "BDF", "LSODA"])

y0 = [2.0, 0.0]

t0 = time.perf_counter()
sol = solve_ivp(system_model, [0, t_end], y0, args=(mu,), method=solver_choice)
dt_sol = time.perf_counter() - t0

t0 = time.perf_counter()
te, ye, nfev_e, ok_e, msg_e = euler_explicit([0, min(t_end, 100)], y0, h_euler, mu)
dt_e = time.perf_counter() - t0

c1, c2, c3 = st.columns(3)
c1.metric(f"Evaluasi Fungsi ({solver_choice})", f"{sol.nfev:,}")
c2.metric(f"Waktu Komputasi ({solver_choice})", f"{dt_sol:.4f} dtk")
c3.metric("Status Euler Manual", "Berhasil" if ok_e else "Gagal / Meledak")

col1, col2 = st.columns(2)
with col1:
    st.subheader(f"Time Domain ({solver_choice})")
    fig1, ax1 = plt.subplots(figsize=(6, 3.8))
    ax1.plot(sol.t, sol.y[0], color="#0f766e", lw=2, label="y1 (Posisi)")
    ax1.set_xlabel("Time (t)")
    ax1.set_ylabel("y1")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend()
    st.pyplot(fig1)

with col2:
    st.subheader("Phase Plane (Limit Cycle)")
    fig2, ax2 = plt.subplots(figsize=(6, 3.8))
    ax2.plot(sol.y[0], sol.y[1], color="#15803d", lw=1.6)
    ax2.set_xlabel("y1 (Posisi)")
    ax2.set_ylabel("y2 (Kecepatan)")
    ax2.grid(True, linestyle=":", alpha=0.5)
    st.pyplot(fig2)

st.subheader("Ringkasan Tabel Kinerja")
st.dataframe(pd.DataFrame([
    {"Metode": f"{solver_choice} (SciPy)", "Interval t": f"[0, {t_end}]", "nfev": sol.nfev, "Waktu (detik)": round(dt_sol, 4), "Status": "Berhasil" if sol.success else "Gagal"},
    {"Metode": f"Euler Eksplisit (h={h_euler})", "Interval t": f"[0, {min(t_end, 100)}]", "nfev": nfev_e, "Waktu (detik)": round(dt_e, 4), "Status": msg_e},
]), use_container_width=True)
