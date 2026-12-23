import h5py
import numpy as np
import matplotlib.pyplot as plt
from chemcomp.helpers.units import AU, MassC, MassO, MassH
import astropy.units as u

with h5py.File("output/disk_classical_a1e-3.h5", "r") as f:
    r_au = f["/disk/r"][:] / AU
    t_myr = f["/disk/t"][:] / u.Myr.to(u.s)
    sg = f["/disk/sigma_g_components"][:]

fig, axes = plt.subplots(1, 3, figsize=(14, 4))

for target in [0.0, 0.5, 1.0, 5.0]:
    idx = np.argmin(np.abs(t_myr - target))
    sig_C = sg[idx, :, 0, 0]
    sig_O = sg[idx, :, 0, 1]
    sig_H = sg[idx, :, 0, 12]

    CO_ratio = (sig_C / sig_O) * (MassO / MassC)
    CH_ratio = (sig_C / sig_H) * (MassH / MassC)
    OH_ratio = (sig_O / sig_H) * (MassH / MassO)

    axes[0].plot(r_au, CO_ratio, label=f"t = {target} Myr")
    axes[1].plot(r_au, CH_ratio, label=f"t = {target} Myr")
    axes[2].plot(r_au, OH_ratio, label=f"t = {target} Myr")

titles = ["(C/O) gas", "(C/H) gas", "(O/H) gas"]
for ax, title in zip(axes, titles):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.1, 100)
    ax.set_xlabel("r (AU)")
    ax.set_ylabel(title)
    ax.legend()

axes[0].set_ylim(1e-2, 1e1)
axes[1].set_ylim(1e-5, 1e-1)
axes[2].set_ylim(1e-5, 1e-1)
plt.tight_layout()
plt.savefig("figA1_classical_a1e-3.png", dpi=150)