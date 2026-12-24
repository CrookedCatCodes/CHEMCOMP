import h5py
import astropy.units as u
from chemcomp.helpers.units import MassC, MassO, MassH

with h5py.File("output/wasp77Ab_test.h5", "r") as f:
    t_myr = f["/planet/t"][-1] / u.Myr.to(u.s)
    a_au = f["/planet/a_p"][-1] / u.au.to(u.cm)
    M_jup = f["/planet/M"][-1] / u.M_jup.to(u.g)
    M_c_me = f["/planet/M_c"][-1] / u.M_earth.to(u.g)
    M_a_me = f["/planet/M_a"][-1] / u.M_earth.to(u.g)
    comp_a = f["/planet/comp_a"][-1, 0, :]

m_C, m_O, m_H = comp_a[0], comp_a[1], comp_a[12]

CH = (m_C / m_H) * (MassH / MassC)
OH = (m_O / m_H) * (MassH / MassO)
CO = (m_C / m_O) * (MassO / MassC)

print(f"t = {t_myr:.2f} Myr | a_p = {a_au:.2f} AU | M = {M_jup:.2f} M_jup")
print(f"Core M_c = {M_c_me:.2f} M_e | Envelope M_a = {M_a_me:.2f} M_e")
print(f"C/H = {CH:.2e} | O/H = {OH:.2e} | C/O = {CO:.3f}")