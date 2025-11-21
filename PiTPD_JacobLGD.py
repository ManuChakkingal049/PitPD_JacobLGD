import streamlit as st
import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt

# -------------------------------------------------------------
# Utility functions
# -------------------------------------------------------------

def vasicek_pit_pd(ttc_pd, rho, x):
    a = norm.ppf(ttc_pd)
    return norm.cdf((a - np.sqrt(rho) * x) / np.sqrt(1 - rho))


def frye_pit_lgd(ttc_pd, el, rho, dr):
    A = norm.ppf(ttc_pd)
    E = norm.ppf(el)
    C = norm.ppf(dr)
    numerator = norm.cdf(C - (A - E) / np.sqrt(1 - rho))
    return numerator / dr

# -------------------------------------------------------------
# Streamlit UI
# -------------------------------------------------------------

def main():
    st.title("PIT PD & PIT LGD Visualizer — Vasicek + Frye Model")

    st.markdown("""
    This tool visualizes **Point-in-Time (PIT) PD** and **PIT LGD** under different scenarios.
    You can toggle TTC PD, EL, and rho for multiple scenarios.
    """)

    # ---------------- Display Equations ----------------
    st.subheader("Model Equations")

    st.latex(r"""
    PD_{PIT}(x) = \Phi\left(\frac{\Phi^{-1}(PD_{TTC}) - \sqrt{\rho}\,x}{\sqrt{1-\rho}}\right)
    """)

    st.latex(r"""
    LGD_{PIT} = \frac{1}{DR} \, \Phi\left( \Phi^{-1}(DR) - \frac{\Phi^{-1}(PD) - \Phi^{-1}(EL)}{\sqrt{1-\rho}} \right)
    """)

    st.latex(r"""
    EL_{PIT} = PD_{PIT} \times LGD_{PIT}
    """)

    # ---------------- Scenario controls ----------------
    st.sidebar.header("Model Inputs")
    num_scenarios = st.sidebar.slider("Number of scenarios", 1, 3, 2)

    scenarios = []
    for i in range(num_scenarios):
        st.sidebar.subheader(f"Scenario {i+1}")
        ttc_pd = st.sidebar.number_input(f"TTC PD (Scenario {i+1})", 0.0001, 1.0, 0.02, format="%.4f")
        el = st.sidebar.number_input(f"EL (Scenario {i+1})", 0.0001, 1.0, 0.01, format="%.4f")
        rho = st.sidebar.number_input(f"Rho (Scenario {i+1})", 0.001, 0.99, 0.10, format="%.3f")
        scenarios.append({"ttc_pd": ttc_pd, "el": el, "rho": rho})

    # Range of macro factor X
    x_vals = np.linspace(-3, 3, 300)

    # ---------------- PIT PD Plot ----------------
    fig1, ax1 = plt.subplots()
    for idx, sc in enumerate(scenarios):
        pit_pds = vasicek_pit_pd(sc["ttc_pd"], sc["rho"], x_vals)
        ax1.plot(x_vals, pit_pds, label=f"Scenario {idx+1}")
    ax1.set_title("PIT PD vs Systematic Factor X")
    ax1.set_xlabel("Systematic Factor X (Economic State)")
    ax1.set_ylabel("PIT PD")
    ax1.legend()
    st.pyplot(fig1)

    # ---------------- PIT LGD Plot ----------------
    fig2, ax2 = plt.subplots()
    for idx, sc in enumerate(scenarios):
        pit_pds = vasicek_pit_pd(sc["ttc_pd"], sc["rho"], x_vals)
        pit_lgds = frye_pit_lgd(sc["ttc_pd"], sc["el"], sc["rho"], pit_pds)
        ax2.plot(x_vals, pit_lgds, label=f"Scenario {idx+1}")
    ax2.set_title("PIT LGD vs Systematic Factor X (Frye Model)")
    ax2.set_xlabel("Systematic Factor X")
    ax2.set_ylabel("PIT LGD")
    ax2.legend()
    st.pyplot(fig2)

    # ---------------- PIT Expected Loss Plot ----------------
    fig3, ax3 = plt.subplots()
    for idx, sc in enumerate(scenarios):
        pit_pds = vasicek_pit_pd(sc["ttc_pd"], sc["rho"], x_vals)
        pit_lgds = frye_pit_lgd(sc["ttc_pd"], sc["el"], sc["rho"], pit_pds)
        losses = pit_pds * pit_lgds
        ax3.plot(x_vals, losses, label=f"Scenario {idx+1}")
    ax3.set_title("PIT Expected Loss vs Systematic Factor X")
    ax3.set_xlabel("Systematic Factor X")
    ax3.set_ylabel("Expected Loss = PIT PD × PIT LGD")
    ax3.legend()
    st.pyplot(fig3)


if __name__ == "__main__":
    main()
