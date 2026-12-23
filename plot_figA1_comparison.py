import h5py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import astropy.units as u
from chemcomp.helpers.units import AU, MassC, MassO, MassH


def load_disk(filepath):
    """Load radial grid (AU), time (Myr), gas components, and initial T(r)."""
    with h5py.File(filepath, "r") as f:
        r_au = f["/disk/r"][:] / AU
        t_myr = f["/disk/t"][:] / u.Myr.to(u.s)
        sg = f["/disk/sigma_g_components"][:]
        T_0 = f["/disk/T"][0, :]
    return r_au, t_myr, sg, T_0


times = [0.0, 0.5, 1.0, 5.0]
linestyles = [":", "-.", "--", "-"]
linewidths = [1.5, 1.6, 1.8, 2.1]
alphas = [0.70, 0.85, 0.92, 1.0]

classical_color = "#0072B2"  # deep blue
paper3_color = "#D55E00"     # vermilion orange-red

runs = [
    (r"$\alpha = 10^{-3}$", "output/disk_classical_a1e-3.h5", "output/disk_paper3_a1e-3.h5"),
    (r"$\alpha = 10^{-4}$", "output/disk_classical_a1e-4.h5", "output/disk_paper3_a1e-4.h5"),
]

snowlines = [
    (350, "Org"),
    (150, r"$\mathrm{H_2O}$"),
    (130, "Volc"),
    (70, r"$\mathrm{CO_2}$"),
    (30, r"$\mathrm{CH_4}$"),
    (20, "CO"),
]

fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)

for row, (alpha_label, classical_path, paper3_path) in enumerate(runs):
    for path, color in [(classical_path, classical_color), (paper3_path, paper3_color)]:
        r_au, t_myr, sg, T_0 = load_disk(path)

        for k, target in enumerate(times):
            idx = np.argmin(np.abs(t_myr - target))
            sig_C = sg[idx, :, 0, 0]
            sig_O = sg[idx, :, 0, 1]
            sig_H = sg[idx, :, 0, 12]

            with np.errstate(divide="ignore", invalid="ignore"):
                CO_ratio = (sig_C / sig_O) * (MassO / MassC)
                CH_ratio = (sig_C / sig_H) * (MassH / MassC)
                OH_ratio = (sig_O / sig_H) * (MassH / MassO)

            style = dict(color=color, ls=linestyles[k], lw=linewidths[k], alpha=alphas[k])
            axes[row, 0].plot(r_au, CO_ratio, **style)
            axes[row, 1].plot(r_au, CH_ratio, **style)
            axes[row, 2].plot(r_au, OH_ratio, **style)

    # This will mark snowlines using T_0 from the Paper III run
    for col in range(3):
        ax = axes[row, col]
        for T_cond, name in snowlines:
            if T_0.min() < T_cond < T_0.max():
                r_ice = r_au[np.argmin(np.abs(T_0 - T_cond))]
                ls = ":" if name == "Volc" else "--"
                ax.axvline(r_ice, color="0.55", ls=ls, lw=0.85, alpha=0.65)
                ha = "left" if name == "Volc" else "right"
                ax.text(
                    r_ice, 0.98, name,
                    transform=ax.get_xaxis_transform(),
                    rotation=90, va="top", ha=ha,
                    fontsize=7.5, color="0.25",
                    bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=0.6),
                )

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.1, 100)
        ax.grid(True, which="major", alpha=0.22, ls=":")
        ax.tick_params(which="both", direction="in", top=True, right=True)
        if row == 1:
            ax.set_xlabel("r (AU)")

    axes[row, 0].set_ylim(1e-2 if row == 0 else 1e-3, 1e1)
    axes[row, 1].set_ylim(1e-5, 1e-1)
    axes[row, 2].set_ylim(1e-5, 1e-1)

    axes[row, 0].set_ylabel(f"{alpha_label}\n(C/O) gas")
    axes[row, 1].set_ylabel("(C/H) gas")
    axes[row, 2].set_ylabel("(O/H) gas")

# Proxy legends: model colors (top-left) and time linestyles (top-middle)
model_handles = [
    Line2D([0], [0], color=classical_color, lw=2.2, label="Classical model"),
    Line2D([0], [0], color=paper3_color, lw=2.2, label="Paper III (trap + soot)"),
]
axes[0, 0].legend(handles=model_handles, loc="lower left", fontsize=9, framealpha=0.92)

time_handles = [
    Line2D([0], [0], color="black", ls=ls, lw=lw, alpha=a, label=f"t = {t} Myr")
    for ls, lw, a, t in zip(linestyles, linewidths, alphas, times)
]
axes[0, 1].legend(handles=time_handles, loc="lower left", fontsize=9, framealpha=0.92)

plt.tight_layout()
plt.savefig("figA1_paper3_comparison.png", dpi=150, bbox_inches="tight")
print("Saved figA1_paper3_comparison.png")