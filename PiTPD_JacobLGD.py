import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

# -------------------------------------------------------------------
# --- Core models ---------------------------------------------------
# -------------------------------------------------------------------

def vasicek_pd(PD, rho, x):
    """Vasicek conditional PIT PD."""
    a = norm.ppf(PD)
    return norm.cdf((a - np.sqrt(rho)*x) / np.sqrt(1 - rho))

def frye_lgd(PD, EL, rho, DR):
    """
    Jacob Frye systematic LGD.
    PD = TTC PD
    EL = TTC expected loss (PD * LGD)
    DR = PIT default rate (conditional DR)
    """
    A = norm.ppf(PD)
    E = norm.ppf(EL)
    C = norm.ppf(DR)

    lgd_num = norm.cdf(C - (A - E) / np.sqrt(1 - rho))
    return lgd_num / DR


# -------------------------------------------------------------------
# --- Streamlit UI --------------------------------------------------
# -------------------------------------------------------------------

st.title("PIT PD, Frye PIT LGD, PIT Loss Visualizer")
st.write("""
This tool lets you explore the **Vasicek PIT PD model** and the **Jacob Frye PIT LGD model**,  
and how economic conditions drive:
- Default rates (PD),
- Recoveries/LGD,
- Total losses.

You can also compare **multiple macro scenarios** on one plot.
""")

# -------------------------------------------------------------
# Sidebar inputs
# -------------------------------------------------------------
st.sidebar.header("Model Inputs")

PD = st.sidebar.number_input("TTC PD", 0.0001, 0.50, 0.02, format="%.4f")
TTC_LGD = st.sidebar.number_input("TTC LGD", 0.01, 1.00, 0.45, format="%.2f")

# Expected Loss (optional but computed automatically)
EL = PD * TTC_LGD
st.sidebar.write(f"**TTC Expected Loss = PD × LGD = {EL:.4f}**")

rho = st.sidebar.slider("Correlation ρ", 0.01, 0.40, 0.10)

st.sidebar.subheader("Scenarios (PIT DR)")
n_scen = st.sidebar.selectbox("Number of scenarios", [1, 2, 3], index=1)

scenario_DRs = []
for i in range(n_scen):
    scenario_DRs.append(
        st.sidebar.slider(
            f"Scenario {i+1} PIT DR",
            PD, 0.50, PD * 7,
            PD * (i + 2),  # default increases
            key=f"dr_{i}"
        )
    )

# -------------------------------------------------------------
# Display formulas (LaTeX)
# -------------------------------------------------------------
st.markdown("""
# 📘 Methodology & Formulas

### **1. TTC PD → PIT PD (Vasicek Model)**  
The asset variable:
\[
Z = \sqrt{\rho}\,X + \sqrt{1-\rho}\,\epsilon
\]

PIT PD conditional on macro factor \(X\):
\[
PD(X) = \Phi\left(\frac{\Phi^{-1}(PD_{TTC}) - \sqrt{\rho}X}{\sqrt{1-\rho}}\right)
\]

This links **PD to the macroeconomy**.

---

### **2. Jacob Frye Systematic LGD**
Unconditional expected loss:
\[
EL = PD_{TTC}\times LGD_{TTC}
\]

Frye’s PIT LGD formula:
\[
LGD(X) = 
\frac{
\Phi\left(
\Phi^{-1}(DR(X)) - 
\frac{
\Phi^{-1}(PD) - \Phi^{-1}(EL)
}{
\sqrt{1-\rho}
}
\right)
}{
DR(X)
}
\]

Meaning:
- In bad economic states → **high DR** → **high LGD**
- In good states → DR ↓ → LGD ↓

---

### **3. PIT Loss**
\[
Loss(X) = PD(X) \times LGD(X)
\]

""")

# -------------------------------------------------------------
# Calculate PIT curves and scenarios
# -------------------------------------------------------------
x_vals = np.linspace(-3, 3, 200)
pit_pd_curve = vasicek_pd(PD, rho, x_vals)

# -------------------------------------------------------------
# Plot
# -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(x_vals, pit_pd_curve, label="PIT PD (Vasicek)", linewidth=2)

colors = ["red", "green", "purple"]

for i, DR in enumerate(scenario_DRs):
    color = colors[i % len(colors)]

    lgd = frye_lgd(PD, EL, rho, DR)
    loss = DR * lgd

    # Recover X associated with DR
    C = norm.ppf(DR)
    A = norm.ppf(PD)
    X = (A - C * np.sqrt(1 - rho)) / np.sqrt(rho)

    ax.scatter([X], [DR], color=color, label=f"Scenario {i+1}: DR={DR:.1%}", s=80)
    ax.text(X, DR, f"\nLGD={lgd:.1%}\nLoss={loss:.1%}",
            fontsize=9, color=color)

ax.set_title("PIT PD Curve With PIT LGD & Loss (Frye)")
ax.set_xlabel("Systematic Factor X")
ax.set_ylabel("Probability")
ax.grid(True)
ax.legend()

st.pyplot(fig)

# -------------------------------------------------------------
# Scenario output table
# -------------------------------------------------------------
st.write("## Scenario Results")

for i, DR in enumerate(scenario_DRs):
    lgd = frye_lgd(PD, EL, rho, DR)
    st.write(
        f"### Scenario {i+1}\n"
        f"- PIT DR = **{DR:.2%}**\n"
        f"- PIT LGD (Frye) = **{lgd:.2%}**\n"
        f"- PIT Loss = **{(DR*lgd):.2%}**\n"
    )
