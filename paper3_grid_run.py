import os

# IMP: Keep each parallel worker to 1 math thread so 8 workers don't fight over CPU cores
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import csv
import io
import time
import contextlib
import multiprocessing
import numpy as np
import astropy.units as u

import chemcomp.disks
import chemcomp.planets
from chemcomp.helpers import OUTPUT_PATH
from chemcomp.helpers.main_helpers import get_acc_models
from chemcomp.helpers.units import AU, MassC, MassO, MassH

# ======================================================================
# 1. PAPER III TABLE C.1 SYSTEMS
#    Smoke-test WASP-77A b first; then add the other 8 systems below!
# ======================================================================
SYSTEMS = {
    "WASP-77A b": {
        "M_star": 1.00, "R_disc": 150.0, "dtg": 0.016,
        "CH": -0.01, "OH": -0.01, "MgH": -0.07, "SiH": 0.00, "FeH": 0.00, "SH": -0.24,
        "M_p": 1.76,
        "CH_lo": (1.03 - 0.30) * 1e-4, "CH_hi": (1.03 + 0.50) * 1e-4,
        "OH_lo": (1.72 - 0.43) * 1e-4, "OH_hi": (1.72 + 0.64) * 1e-4,
    },
    "tau Boo b": {
        "M_star": 1.38, "R_disc": 188.0, "dtg": 0.030,
        "CH": 0.29, "OH": 0.30, "MgH": 0.16, "SiH": 0.34, "FeH": 0.26, "SH": 0.24,
        "M_p": 6.24,
        "CH_lo": (17.3 - 8.3) * 1e-4, "CH_hi": (17.3 + 13.0) * 1e-4,
        "OH_lo": (17.2 - 8.4) * 1e-4, "OH_hi": (17.2 + 13.0) * 1e-4,
    },
    "WASP-121 b": {
        "M_star": 1.36, "R_disc": 186.0, "dtg": 0.022,
        "CH": 0.067, "OH": 0.165, "MgH": 0.046, "SiH": 0.195, "FeH": 0.164, "SH": 0.144,
        "M_p": 1.20,
        "CH_lo": (81.0 - 16.0) * 1e-4, "CH_hi": (81.0 + 21.0) * 1e-4,
        "OH_lo": (87.0 - 16.0) * 1e-4, "OH_hi": (87.0 + 20.0) * 1e-4,
    },
    "TrES-3 b": {
        "M_star": 0.928, "R_disc": 143.0, "dtg": 0.013,
        "CH": -0.17, "OH": -0.034, "MgH": -0.15, "SiH": -0.14, "FeH": -0.23, "SH": -0.12,
        "M_p": 1.801,
        "CH_lo": (10.3 - 9.9) * 1e-4, "CH_hi": (10.3 + 110.0) * 1e-4,
        "OH_lo": (22.9 - 20.0) * 1e-4, "OH_hi": (22.9 + 140.0) * 1e-4,
    },
    "Kepler-13A b": {
        "M_star": 1.72, "R_disc": 220.0, "dtg": 0.024,
        "CH": 0.16, "OH": 0.17, "MgH": 0.24, "SiH": 0.22, "FeH": 0.16, "SH": 0.24,
        "M_p": 9.28,
        "CH_lo": (10.9 - 10.0) * 1e-4, "CH_hi": (10.9 + 210.0) * 1e-4,
        "OH_lo": (21.4 - 20.0) * 1e-4, "OH_hi": (21.4 + 260.0) * 1e-4,
    },
    "HAT-P-2 b": {
        "M_star": 1.33, "R_disc": 184.0, "dtg": 0.022,
        "CH": 0.105, "OH": 0.14, "MgH": 0.174, "SiH": 0.16, "FeH": 0.10, "SH": 0.18,
        "M_p": 9.02,
        "CH_lo": (150.0 - 140.0) * 1e-4, "CH_hi": (150.0 + 2000.0) * 1e-4,
        "OH_lo": (288.0 - 260.0) * 1e-4, "OH_hi": (288.0 + 2300.0) * 1e-4,
    },
    "WASP-74 b": {
        "M_star": 1.191, "R_disc": 170.0, "dtg": 0.036,
        "CH": 0.36, "OH": 0.37, "MgH": 0.27, "SiH": 0.40, "FeH": 0.38, "SH": 0.40,
        "M_p": 0.826,
        "CH_lo": max(139.0 - 140.0, 0.0) * 1e-4, "CH_hi": (139.0 + 2200.0) * 1e-4,
        "OH_lo": (295.0 - 260.0) * 1e-4, "OH_hi": (295.0 + 2500.0) * 1e-4,
    },
    "WASP-4 b": {
        "M_star": 0.89, "R_disc": 139.0, "dtg": 0.014,
        "CH": -0.03, "OH": -0.10, "MgH": 0.00, "SiH": 0.02, "FeH": 0.00, "SH": 0.02,
        "M_p": 1.17,
        "CH_lo": max(1.5 - 1.5, 0.0) * 1e-4, "CH_hi": (1.5 + 18.0) * 1e-4,
        "OH_lo": (3.2 - 2.8) * 1e-4, "OH_hi": (3.2 + 20.0) * 1e-4,
    },
    "WASP-19 b": {
        "M_star": 0.965, "R_disc": 147.0, "dtg": 0.019,
        "CH": 0.09, "OH": -0.01, "MgH": 0.20, "SiH": 0.26, "FeH": 0.20, "SH": 0.08,
        "M_p": 1.154,
        "CH_lo": (116.0 - 110.0) * 1e-4, "CH_hi": (116.0 + 2000.0) * 1e-4,
        "OH_lo": (224.0 - 210.0) * 1e-4, "OH_hi": (224.0 + 2500.0) * 1e-4,
    },
}

ALPHAS = [1.0e-4, 5.0e-4, 1.0e-3]
A_INIT_AU = [0.5, 0.8, 1.2, 1.7, 2.3, 3.1, 4.2, 5.6, 7.5, 10.0, 13.0, 17.0, 22.0, 29.0, 38.0]
T_END_MYR = 5.0
N_WORKERS = 10
OUT_CSV = "output/paper3_grid_all9.csv"


def run_single_case(job):
    """Run one (planet, alpha, a_p0) 23-slot Paper III simulation and return summary dict."""
    planet_name, cfg, alpha, a_p0, job_idx = job
    tmp_name = f"_tmp_p3_{job_idx}_{os.getpid()}"
    tmp_h5 = os.path.join(OUTPUT_PATH, f"{tmp_name}.h5")

    defaults = {
        "DEF_R_IN": 0.1 * u.au,
        "DEF_R_OUT": 1000.0 * u.au,
        "DEF_GRIDSIZE": 500,
        "DEF_LIN_SPACING": False,
        "DEF_TIMESTEP": 500.0 * u.yr,
        "DEF_T_END": T_END_MYR * u.Myr,
    }

    chem_conf = {
        "use_FeH": False,
        "CH": cfg["CH"], "OH": cfg["OH"], "MgH": cfg["MgH"],
        "SiH": cfg["SiH"], "FeH": cfg["FeH"], "SH": cfg["SH"],
        "C_frac": 0.6, "CO_frac": 0.29, "CO2_frac": 0.1, "CH4_frac": 0.01,
        "paper3_chem": True, "trap_frac": 0.5,
    }

    try:
        # Silence chemcomp's verbose per-step printouts inside parallel workers
        with contextlib.redirect_stdout(io.StringIO()):
            chemistry = chemcomp.disks.Chemistry(chem_conf)
            disk = chemcomp.disks.DiskLabDisk(
                defaults,
                chemistry=chemistry,
                M_STAR=cfg["M_star"] * u.M_sun,
                ALPHA=alpha,
                ALPHAHEIGHT=1.0e-4,
                M0=0.07 * cfg["M_star"] * u.M_sun,
                R0=cfg["R_disc"] * u.au,
                DTG_total=cfg["dtg"],
                static=False,
                evaporation=True,
                static_stokes=False,
                tau_disk=1.0e4 * u.yr,
                begin_photoevap=10.0 * u.Myr,
                temp_evol=False,
                evap_width=1.0e-3 * u.au,
            )
            acc = get_acc_models(
                {"u_frag": 5.0 * u.m / u.s, "epsilon_p": 0.5},
                {"kappa_env": 0.05 * u.cm**2 / u.g, "f_machida": 1, "f_disk_max": 1.0},
            )
            planet = chemcomp.planets.BertPlanet(
                output={
                    "name": tmp_name,
                    "save_disk": False,
                    "save_interval": 5.0e4 * u.yr,
                    "save_disk_interval": 20,
                },
                disk=disk,
                accretion_models=acc,
                matter_removal=True,
                use_heat_torque=True,
                use_dynamical_torque=True,
                migration=True,
                M0_fact=1,
                a_p=a_p0 * u.au,
                t_0=0.05 * u.Myr,
                rho_c=5.5 * u.g / (u.cm**3),
                r_in=0.2 * u.au,
                M_end=cfg["M_p"] * u.jupiterMass,
                force_insitu=True,
                keep_peb_iso=True,
                use_pebiso_diffusion=False,
                pebiso_start=False,
            )
            planet.grow_mass()

        # Extract final planetary quantities directly from RAM
        t_myr = float(planet.t) / u.Myr.to(u.s)
        a_final_au = float(planet.a_p) / AU
        M_jup = float(planet.M) / u.M_jup.to(u.g)
        M_c_me = float(planet.M_c) / u.M_earth.to(u.g)
        M_a_me = float(planet.M_a) / u.M_earth.to(u.g)

        m_C = float(planet.comp_a[0, 0])
        m_O = float(planet.comp_a[0, 1])
        m_H = float(planet.comp_a[0, 12])
        CH = (m_C / m_H) * (MassH / MassC) if m_H > 0 else np.nan
        OH = (m_O / m_H) * (MassH / MassO) if m_H > 0 else np.nan
        CO = (m_C / m_O) * (MassO / MassC) if m_O > 0 else np.nan

        # Exact snowline radii for this (star, alpha) disk
        r_au = planet.disk.r / AU
        ice_idx = planet.disk._chem.get_position_of_ice(planet.disk.T)
        def snow_r(slot):
            return float(r_au[min(int(ice_idx[slot]), len(r_au) - 1)])

        r_Org, r_H2O, r_CO2, r_CH4, r_CO = (
            snow_r(19), snow_r(7), snow_r(4), snow_r(3), snow_r(1)
        )

        if a_p0 < r_H2O:
            region = "Inside H2O"
        elif a_p0 < r_CO2:
            region = "Between H2O and CO2"
        else:
            region = "Outside CO2"

        reached_mass = M_jup >= 0.99 * cfg["M_p"]
        pass_time = t_myr >= 1.0
        match_CH = (cfg["CH_lo"] <= CH <= cfg["CH_hi"])
        match_OH = (cfg["OH_lo"] <= OH <= cfg["OH_hi"])
        selected = bool(reached_mass and pass_time and match_CH and match_OH)

        return {
            "planet": planet_name, "alpha": alpha, "a_init_au": a_p0,
            "t_myr": round(t_myr, 4), "a_final_au": round(a_final_au, 4),
            "M_jup": round(M_jup, 4), "M_c_me": round(M_c_me, 2), "M_a_me": round(M_a_me, 2),
            "CH": CH, "OH": OH, "CO": CO,
            "r_Org": round(r_Org, 4), "r_H2O": round(r_H2O, 4),
            "r_CO2": round(r_CO2, 4), "r_CH4": round(r_CH4, 4), "r_CO": round(r_CO, 4),
            "region": region, "reached_mass": reached_mass,
            "pass_time": pass_time, "selected": selected, "status": "OK",
        }

    except Exception as e:
        return {
            "planet": planet_name, "alpha": alpha, "a_init_au": a_p0,
            "t_myr": np.nan, "a_final_au": np.nan, "M_jup": np.nan,
            "M_c_me": np.nan, "M_a_me": np.nan, "CH": np.nan, "OH": np.nan, "CO": np.nan,
            "r_Org": np.nan, "r_H2O": np.nan, "r_CO2": np.nan, "r_CH4": np.nan, "r_CO": np.nan,
            "region": "ERR", "reached_mass": False, "pass_time": False,
            "selected": False, "status": f"ERROR: {e}",
        }

    finally:
        # Always remove temporary .h5 file so output/ stays clean
        if os.path.exists(tmp_h5):
            os.remove(tmp_h5)


if __name__ == "__main__":
    os.makedirs(OUTPUT_PATH, exist_ok=True)
    jobs = []
    idx = 0
    for pname, cfg in SYSTEMS.items():
        for alpha in ALPHAS:
            for a_p0 in A_INIT_AU:
                jobs.append((pname, cfg, alpha, float(a_p0), idx))
                idx += 1

    total = len(jobs)
    print(f"Launching {total} Paper III simulations across {N_WORKERS} CPU workers...")
    t_start = time.time()
    results = []

    with multiprocessing.Pool(processes=N_WORKERS) as pool:
        for done, res in enumerate(pool.imap_unordered(run_single_case, jobs), start=1):
            results.append(res)
            if done % 10 == 0 or done == total or res["status"] != "OK":
                elapsed = time.time() - t_start
                print(
                    f"[{done}/{total}] {res['planet']} | a0={res['a_init_au']} AU "
                    f"| alpha={res['alpha']:.0e} | sel={res['selected']} "
                    f"| {res['status']} ({elapsed:.1f}s)"
                )

    # Sort neatly by (planet, alpha, a_init_au) before writing CSV
    results.sort(key=lambda r: (r["planet"], r["alpha"], r["a_init_au"]))
    fieldnames = list(results[0].keys())
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    n_sel = sum(r["selected"] for r in results)
    n_err = sum(r["status"] != "OK" for r in results)
    print(f"\nDONE in {time.time() - t_start:.1f}s -> saved {OUT_CSV}")
    print(f"Matched Paper III cuts (selected=True): {n_sel}/{total} | Errors: {n_err}")