import numpy as np
import astropy.units as u

# (M_star [Msun], R_star [Rsun], Teff [K], P_s [d] or None, vsini [km/s] or None,
#  M_p [Mjup], R_p [Rjup], a [AU], P_orb [d], Paper III Table 1 ref)
SYSTEMS = {
    "WASP-77A b":   (1.00,  0.955, 5500, None,  4.0,  1.76,  1.210, 0.0240, 1.3600, "0.3-3    / 8e-3"),
    "tau Boo b":    (1.38,  1.430, 6466, 3.2,   None, 6.24,  1.140, 0.0490, 3.3125, ">=4-40   / 2"),
    "WASP-121 b":   (1.36,  1.458, 6460, None,  13.5, 1.20,  1.753, 0.0260, 1.2749, ">=1-10   / 1e-3"),
    "TrES-3 b":     (0.928, 0.830, 5650, None,  2.0,  1.801, 1.336, 0.0226, 1.3062, "0.2-2    / 4e-3"),
    "Kepler-13A b": (1.72,  1.710, 7650, None,  78.0, 9.28,  1.512, 0.0364, 1.7636, ">>5      / 0.1"),
    "HAT-P-2 b":    (1.33,  1.540, 6380, None,  20.8, 9.02,  0.951, 0.0681, 5.6335, ">=8-80   / 80"),
    "WASP-74 b":    (1.191, 1.444, 5883, None,  5.85, 0.826, 1.312, 0.0334, 2.1378, "6-60     / 2e-2"),
    "WASP-4 b":     (0.89,  0.915, 5488, 22.2,  None, 1.17,  1.349, 0.0229, 1.3382, "0.4-4    / 3e-3"),
    "WASP-19 b":    (0.965, 1.004, 5500, 10.5,  None, 1.154, 1.410, 0.0166, 0.7888, "0.1-1    / 2e-4"),
}

print("=" * 98)
print(f"{'Planet':<13} | {'Teff':>5} | {'Kraft?':<8} | {'P_s(d)':>6} | {'tau_realign (Gyr)':<17} | {'tau_circ (Gyr)':>14} | {'Paper III Table 1'}")
print("-" * 98)

for name, (M_star, R_star, Teff, P_s, vsini, M_p, R_p, a_au, P_orb, ref) in SYSTEMS.items():
    if P_s is None:
        P_s = (2.0 * np.pi * R_star * u.R_sun.to(u.km)) / (vsini * 86400.0)

    M_p_msun = M_p * u.M_jup.to(u.M_sun)
    a_over_Rp = (a_au * u.au.to(u.R_jup)) / R_p
    P_orb_gyr = P_orb * u.d.to(u.Gyr)

    # Eq. (D.1) Jackson et al. (2008), Q_p / k_2p = 1e6
    tau_circ = (4.0 / 63.0) * 1e6 * (M_p_msun / M_star) * (a_over_Rp**5) * (P_orb_gyr / (2.0 * np.pi))

    # Eq. (D.2) Lai (2012), kappa = 0.1, Q_10 / k_10 = 1e6 - 1e7
    rho_rel = M_star / (R_star**3)
    tau_realign_hi = 4.3 * (M_star / (1e3 * M_p_msun))**2 * rho_rel * (10.0 / P_s) * (P_orb**4)
    tau_realign_lo = 0.1 * tau_realign_hi

    kraft = "Hot (>=)" if Teff >= 6250 else "Cool"
    prefix = ">=" if Teff >= 6250 else "  "
    realign_str = f"{prefix}{tau_realign_lo:.2g} - {tau_realign_hi:.2g}"

    print(f"{name:<13} | {Teff:>5} | {kraft:<8} | {P_s:>6.1f} | {realign_str:<17} | {tau_circ:>14.2e} | {ref}")

print("=" * 98)