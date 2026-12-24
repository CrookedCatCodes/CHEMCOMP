import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ======================================================================
# 1. LOAD DATA & PAPER III TABLE C.1(b) OBSERVATIONAL CONSTRAINTS
# ======================================================================
CSV_PATH = "output/paper3_grid_all9.csv"
df = pd.read_csv(CSV_PATH)

# Asplund et al. (2009) solar abundances used in CHEMCOMP
CH_SUN = 2.69e-4
OH_SUN = 4.90e-4

# Format: (CH_val, CH_err_lo, CH_err_hi, OH_val, OH_err_lo, OH_err_hi, CO_val, CO_err_lo, CO_err_hi)
# C/H and O/H in units of 1e-4 (from Paper III Table C.1b)
OBS = {
    "WASP-77A b":   (1.03,   0.30,   0.50,   1.72,  0.43,   0.64,  0.59, 0.08, 0.08),
    "tau Boo b":    (17.3,   8.3,   13.0,   17.2,   8.4,   13.0,   1.00, 0.01, 0.00),
    "WASP-121 b":   (81.0,  16.0,   21.0,   87.0,  16.0,   20.0,   0.92, 0.03, 0.02),
    "TrES-3 b":     (10.3,   9.9,  110.0,   22.9,  20.0,  140.0,   0.45, 0.32, 0.32),
    "Kepler-13A b": (10.9,  10.0,  210.0,   21.4,  20.0,  260.0,   0.51, 0.29, 0.29),
    "HAT-P-2 b":    (150.0, 140.0, 2000.0, 288.0, 260.0, 2300.0,   0.52, 0.30, 0.30),
    "WASP-74 b":    (139.0, 140.0, 2200.0, 295.0, 260.0, 2500.0,   0.47, 0.35, 0.35),
    "WASP-4 b":     (1.5,    1.5,   18.0,    3.2,   2.8,   20.0,   0.47, 0.35, 0.35),
    "WASP-19 b":    (116.0, 110.0, 2000.0, 224.0, 210.0, 2500.0,   0.52, 0.28, 0.28),
}
PLANET_ORDER = list(OBS.keys())

# ======================================================================
# 2. PRINT 9-PLANET VERIFICATION SUMMARY TABLE
# ======================================================================
print("\n" + "=" * 96)
print(f"{'Planet':<14} {'Reached M':>9} {'Sel':>5} {'a_final (AU)':>16} {'Alphas'}")
print("-" * 96)
for p in PLANET_ORDER:
    sub = df[df["planet"] == p]
    n_reach = int(sub["reached_mass"].sum())
    sel = sub[sub["selected"]]
    n_sel = len(sel)
    if n_sel > 0:
        regs = ", ".join(sorted(sel["region"].unique()))
        a_rng = f"{sel['a_final_au'].min():.2f} - {sel['a_final_au'].max():.2f}"
        alps = ", ".join(f"{a:.0e}" for a in sorted(sel["alpha"].unique()))
    else:
        regs, a_rng, alps = "NONE (check grid/cuts)", "-", "-"
    print(f"{p:<14} {n_reach:>3}/{len(sub):<3} {n_sel:>5} {regs:<38} {a_rng:>16} {alps}")
print("=" * 96 + "\n")

# ======================================================================
# 3. FIGURE 1: log10((C/H)/(C/H)_sun) vs log10((O/H)/(O/H)_sun)
# ======================================================================
fig, ax = plt.subplots(figsize=(8.2, 6.8))

REGION_STYLE = {
    "Inside H2O":          {"color": "#0072B2", "marker": "o", "s": 62, "zorder": 4},
    "Between H2O and CO2": {"color": "#7B3294", "marker": "s", "s": 58, "zorder": 5},
    "Outside CO2":         {"color": "#D55E00", "marker": "^", "s": 68, "zorder": 6},
}

# Plot grey observational error crosses first
LABEL_OFFSETS = {
    "WASP-77A b":   (-10, -14),
    "tau Boo b":    (-48,   8),
    "WASP-121 b":   (  8,   8),
    "TrES-3 b":     ( 10, -10),
    "Kepler-13A b": (-72,  -6),
    "HAT-P-2 b":    (  8,  10),
    "WASP-74 b":    ( 10,  -2),
    "WASP-4 b":     (  8, -12),
    "WASP-19 b":    (-62,   6),
}

for p in PLANET_ORDER:
    ch, ch_lo, ch_hi, oh, oh_lo, oh_hi, *_ = OBS[p]
    x_obs = np.log10((oh * 1e-4) / OH_SUN)
    y_obs = np.log10((ch * 1e-4) / CH_SUN)

    # Clamp lower bound safely for log-scale error bar visualization
    oh_low_val = max(oh - oh_lo, 0.05 * oh)
    ch_low_val = max(ch - ch_lo, 0.05 * ch)
    xerr = [[x_obs - np.log10((oh_low_val * 1e-4) / OH_SUN)],
            [np.log10(((oh + oh_hi) * 1e-4) / OH_SUN) - x_obs]]
    yerr = [[y_obs - np.log10((ch_low_val * 1e-4) / CH_SUN)],
            [np.log10(((ch + ch_hi) * 1e-4) / CH_SUN) - y_obs]]

    ax.errorbar(
        x_obs, y_obs, xerr=xerr, yerr=yerr,
        fmt="none", ecolor="0.65", elinewidth=1.4, capsize=3, zorder=2
    )
    dx, dy = LABEL_OFFSETS[p]
    ax.annotate(
        p, (x_obs, y_obs), xytext=(dx, dy), textcoords="offset points",
        fontsize=8.5, fontweight="bold", color="0.25", zorder=7
    )

# Plot matching simulated planets colored by formation region
sel_all = df[df["selected"]].copy()
sel_all["log_OH_sun"] = np.log10(sel_all["OH"] / OH_SUN)
sel_all["log_CH_sun"] = np.log10(sel_all["CH"] / CH_SUN)

for reg, st in REGION_STYLE.items():
    sub = sel_all[sel_all["region"] == reg]
    if len(sub) > 0:
        ax.scatter(
            sub["log_OH_sun"], sub["log_CH_sun"],
            c=st["color"], marker=st["marker"], s=st["s"],
            edgecolors="white", linewidths=0.6, alpha=0.9,
            label=reg, zorder=st["zorder"]
        )

# Solar reference dashed lines (0, 0)
ax.axhline(0.0, color="0.82", ls="--", lw=0.9, zorder=1)
ax.axvline(0.0, color="0.82", ls="--", lw=0.9, zorder=1)

obs_handle = Line2D([0], [0], color="0.65", lw=1.6, marker="+", markersize=7, label="Observations (Table C.1)")
handles, labels = ax.get_legend_handles_labels()
ax.legend(handles=[obs_handle] + handles, loc="upper left", frameon=True, framealpha=0.95, fontsize=9.5)

ax.set_xlabel(r"$\log_{10}\, [(\mathrm{O/H}) / (\mathrm{O/H})_\odot]$", fontsize=12)
ax.set_ylabel(r"$\log_{10}\, [(\mathrm{C/H}) / (\mathrm{C/H})_\odot]$", fontsize=12)
ax.set_title("Paper III Fig. 1 Reproduction: Simulated vs. Observed Hot-Jupiter Metallicities", fontsize=11.5)
ax.set_xlim(-1.6, 2.9)
ax.set_ylim(-1.6, 3.1)
ax.grid(True, ls=":", alpha=0.35)
fig.tight_layout()
fig.savefig("fig1_paper3_CH_OH.png", dpi=180, bbox_inches="tight")
plt.close(fig)
print("Saved fig1_paper3_CH_OH.png")

# ======================================================================
# 4. FIGURE B.1: C/H, O/H, C/O vs. a_{p,init} FOR ALL 9 SYSTEMS
# ======================================================================
ALPHA_STYLE = {
    1.0e-4: {"color": "#0072B2", "marker": "o", "label": r"$\alpha = 10^{-4}$"},
    5.0e-4: {"color": "#009E73", "marker": "s", "label": r"$\alpha = 5\times 10^{-4}$"},
    1.0e-3: {"color": "#D55E00", "marker": "^", "label": r"$\alpha = 10^{-3}$"},
}

fig, axes = plt.subplots(9, 3, figsize=(13.5, 22.5), sharex=True)
col_titles = [r"Atmospheric $\mathrm{C/H}$", r"Atmospheric $\mathrm{O/H}$", r"Atmospheric $\mathrm{C/O}$"]

for row, p in enumerate(PLANET_ORDER):
    sub = df[(df["planet"] == p) & (df["reached_mass"])]
    ch, ch_lo, ch_hi, oh, oh_lo, oh_hi, co, co_lo, co_hi = OBS[p]
    obs_bands = [
        (max(ch - ch_lo, 1e-2) * 1e-4, (ch + ch_hi) * 1e-4),
        (max(oh - oh_lo, 1e-2) * 1e-4, (oh + oh_hi) * 1e-4),
        (max(co - co_lo, 0.0),          co + co_hi),
    ]
    cols = ["CH", "OH", "CO"]

    # Snowlines (show range across viscosities with faint vertical lines)
    snow_sub = df[df["planet"] == p]

    for col in range(3):
        ax = axes[row, col]
        lo, hi = obs_bands[col]
        ax.axhspan(lo, hi, color="0.82", alpha=0.55, zorder=1)

        # Plot snowlines for alpha = 1e-4 and 1e-3
        for a_val, ls_ice in [(1e-4, ":"), (1e-3, "--")]:
            srow = snow_sub[snow_sub["alpha"] == a_val].iloc[0]
            for sname, scol in [("H2O", "r_H2O"), ("CO2", "r_CO2"), ("CH4", "r_CH4")]:
                ax.axvline(srow[scol], color="0.55", ls=ls_ice, lw=0.75, alpha=0.6, zorder=1)
                if row == 0 and a_val == 1e-3 and col == 0:
                    ax.text(
                        srow[scol], 0.96, sname, transform=ax.get_xaxis_transform(),
                        rotation=90, va="top", ha="right", fontsize=7, color="0.35"
                    )

        # Plot open (unselected) and filled (selected) markers by viscosity
        for a_val, st in ALPHA_STYLE.items():
            asub = sub[sub["alpha"] == a_val]
            unsel = asub[~asub["selected"]]
            sel = asub[asub["selected"]]
            if len(unsel) > 0:
                ax.scatter(
                    unsel["a_init_au"], unsel[cols[col]],
                    facecolors="none", edgecolors=st["color"],
                    marker=st["marker"], s=28, lw=1.0, alpha=0.65, zorder=3
                )
            if len(sel) > 0:
                ax.scatter(
                    sel["a_init_au"], sel[cols[col]],
                    facecolors=st["color"], edgecolors="black",
                    marker=st["marker"], s=44, lw=0.6, zorder=5
                )

        ax.set_xscale("log")
        ax.set_xlim(0.35, 50.0)
        if col < 2:
            ax.set_yscale("log")
            ax.set_ylim(2e-5, 2e-1)
        else:
            ax.set_ylim(0.0, 2.2)

        ax.grid(True, which="major", ls=":", alpha=0.3)
        if row == 0:
            ax.set_title(col_titles[col], fontsize=11, fontweight="bold")
        if col == 0:
            ax.set_ylabel(p, fontsize=9.5, fontweight="bold")
        if row == 8:
            ax.set_xlabel(r"$a_{p,\mathrm{init}}$ (AU)", fontsize=10.5)

# Top legend
legend_handles = [
    Line2D([0], [0], marker=st["marker"], color="w", markerfacecolor=st["color"],
           markeredgecolor="black", markersize=7, label=st["label"])
    for st in ALPHA_STYLE.values()
] + [
    Line2D([0], [0], marker="o", color="w", markerfacecolor="black",
           markeredgecolor="black", markersize=6.5, label="Selected (matches C/H, O/H & t ≥ 1 Myr)"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor="none",
           markeredgecolor="0.3", markersize=6.5, label="All runs reaching M_obs"),
]
fig.legend(handles=legend_handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.998), fontsize=9.5)
fig.tight_layout(rect=[0, 0, 1, 0.985])
fig.savefig("figB1_paper3_grid.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved figB1_paper3_grid.png")

# ======================================================================
# 5. FIGURE B.2: FINAL ORBITAL POSITIONS vs. 0.2 AU INNER BOUNDARY
# ======================================================================
fig, ax = plt.subplots(figsize=(10.0, 5.2))

x_positions = np.arange(len(PLANET_ORDER))
alpha_offsets = {1.0e-4: -0.18, 5.0e-4: 0.0, 1.0e-3: 0.18}

for i, p in enumerate(PLANET_ORDER):
    sel = df[(df["planet"] == p) & (df["selected"])]
    for a_val, st in ALPHA_STYLE.items():
        asub = sel[sel["alpha"] == a_val]
        if len(asub) > 0:
            x_jit = np.full(len(asub), i + alpha_offsets[a_val])
            ax.scatter(
                x_jit, asub["a_final_au"],
                c=st["color"], marker=st["marker"], s=58,
                edgecolors="black", linewidths=0.5, alpha=0.9, zorder=4
            )

ax.axhline(0.2, color="black", ls="--", lw=1.3, label="Inner disc boundary (0.2 AU)", zorder=2)
ax.set_yscale("log")
ax.set_ylim(0.12, 85.0)
ax.set_xticks(x_positions)
ax.set_xticklabels(PLANET_ORDER, rotation=28, ha="right", fontsize=9.5)
ax.set_ylabel("Final orbital position (AU)", fontsize=11.5)
ax.set_title("Paper III Fig. B.2 Reproduction: Final Orbital Separations of Selected Runs (t ≥ 1 Myr)", fontsize=11)
ax.grid(True, axis="y", which="major", ls=":", alpha=0.4)

b2_handles = [
    Line2D([0], [0], marker=st["marker"], color="w", markerfacecolor=st["color"],
           markeredgecolor="black", markersize=7.5, label=st["label"])
    for st in ALPHA_STYLE.values()
] + [
    Line2D([0], [0], color="black", ls="--", lw=1.3, label="Inner disc edge (0.2 AU)")
]
ax.legend(handles=b2_handles, loc="upper right", ncol=2, frameon=True, framealpha=0.95, fontsize=9.5)
fig.tight_layout()
fig.savefig("figB2_paper3_final_r.png", dpi=180, bbox_inches="tight")
plt.close(fig)
print("Saved figB2_paper3_final_r.png")