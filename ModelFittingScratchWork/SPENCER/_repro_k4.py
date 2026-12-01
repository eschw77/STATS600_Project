import time
import warnings
warnings.filterwarnings("ignore")

import harmonics_sweep
import lasso_model
import harness
import data_loader

df = lasso_model._base_panel()
airports = tuple(data_loader.TARGET_AIRPORTS)

for n in (1, 2, 4):
    harmonics_sweep._set_n_harmonics(n)
    model = dict(lasso_model.VARIANTS)["widened"](target="tmean")
    t0 = time.time()
    r = harness.evaluate_r_style(model, df, "target15", airports)
    dt = time.time() - t0
    print(f"k={n}: loaded_from_cache={model.loaded_from_cache} "
          f"overall_mse={r.overall_mse:.3f} time={dt:.3f}s", flush=True)
