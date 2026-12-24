import time
import multiprocessing
import pandas as pd
from paper3_grid_run import SYSTEMS, run_single_case

CSV_PATH = "output/paper3_grid_all9.csv"

# 25 surgical fill-in radii around the steep abundance cliffs for tau Boo b & WASP-121 b
EXTRA_POINTS = [
    ("tau Boo b",  5.0e-4, [8.0, 8.5, 9.0, 9.4, 9.7, 10.5]),
    ("tau Boo b",  1.0e-3, [10.4, 10.8, 11.2, 11.6, 12.0, 12.4]),
    ("WASP-121 b", 1.0e-4, [1.9, 2.1, 2.5, 2.7, 2.9]),
    ("WASP-121 b", 5.0e-4, [1.35, 1.5, 1.6, 1.85, 2.0]),
    ("WASP-121 b", 1.0e-3, [1.3, 1.45, 1.55]),
]

if __name__ == "__main__":
    jobs = []
    idx = 1000
    for pname, alpha, radii in EXTRA_POINTS:
        for r0 in radii:
            jobs.append((pname, SYSTEMS[pname], alpha, float(r0), idx))
            idx += 1

    print(f"Running {len(jobs)} targeted refill simulations across 10 workers...")
    t0 = time.time()
    new_rows = []
    with multiprocessing.Pool(processes=10) as pool:
        for done, res in enumerate(pool.imap_unordered(run_single_case, jobs), 1):
            new_rows.append(res)
            if res["selected"] or done % 5 == 0 or done == len(jobs):
                print(
                    f"[{done}/{len(jobs)}] {res['planet']} | a0={res['a_init_au']} AU "
                    f"| alpha={res['alpha']:.0e} | t={res['t_myr']:.2f} Myr "
                    f"| CH={res['CH']:.2e} OH={res['OH']:.2e} CO={res['CO']:.2f} "
                    f"| sel={res['selected']} ({time.time()-t0:.1f}s)"
                )

    df_old = pd.read_csv(CSV_PATH)
    df_new = pd.DataFrame(new_rows)
    df_all = pd.concat([df_old, df_new], ignore_index=True)
    df_all = df_all.drop_duplicates(subset=["planet", "alpha", "a_init_au"], keep="last")
    df_all = df_all.sort_values(["planet", "alpha", "a_init_au"]).reset_index(drop=True)
    df_all.to_csv(CSV_PATH, index=False)
    print(f"\nUpdated {CSV_PATH}: now {len(df_all)} total rows in {time.time()-t0:.1f}s.")