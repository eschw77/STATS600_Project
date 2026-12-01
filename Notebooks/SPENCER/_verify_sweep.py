import time, warnings
warnings.filterwarnings("ignore")

import harmonics_sweep, lasso_model, harness, data_loader

df = lasso_model._base_panel()
airports = tuple(data_loader.TARGET_AIRPORTS)

EXPECTED = {
    "tmax":  {1: 52.752, 2: 51.501, 4: 52.302},
    "tmean": {1: 34.313, 2: 33.189, 4: 34.430},
    "tmin":  {1: 34.041, 2: 33.784, 4: 34.557},
}

t_all = time.time()
all_cached = True
ok = True
for target in ("tmax", "tmean", "tmin"):
    for n in (1, 2, 4):
        harmonics_sweep._set_n_harmonics(n)
        m = dict(lasso_model.VARIANTS)["widened"](target=target)
        t0 = time.time()
        r = harness.evaluate_r_style(m, df, "target15", airports)
        dt = time.time() - t0
        exp = EXPECTED[target][n]
        diff = abs(r.overall_mse - exp)
        match = diff <= 1e-2
        ok = ok and match and m.loaded_from_cache
        all_cached = all_cached and m.loaded_from_cache
        print(f"{target} k={n}: cached={m.loaded_from_cache} "
              f"mse={r.overall_mse:.3f} exp={exp:.3f} diff={diff:.4f} "
              f"time={dt:.3f}s {'OK' if match else 'MISMATCH'}")
print(f"\nTOTAL widened (3 targets x k=1,2,4): {time.time()-t_all:.2f}s "
      f"all_cached={all_cached} all_match={ok}")
