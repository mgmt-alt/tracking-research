**Title:** `modules/calibration=pnlcalib` fails: `pnlcalib` is missing from `plugins/calibration` packages

**Symptom**

With a fresh install from the lock file (`uv pip install -e .`, which installs `plugins/calibration` editable as `tracklab-calibration`), selecting PnLCalib fails at import:

```
File ".../sn_gamestate/calibration/pnlcalib.py", line 19, in <module>
    from pnlcalib.model.cls_hrnet import get_cls_net
ModuleNotFoundError: No module named 'pnlcalib'
```

**Cause**

`plugins/calibration/pyproject.toml` lists the packages explicitly, and `pnlcalib` isn't among them:

```toml
[tool.setuptools.packages.find]
where = ["."]
include = ["sn_calibration_baseline", "tvcalib", "nbjw_calib"]
```

So the editable finder never maps `pnlcalib`, although the folder is in the repo.

**Patch**

```diff
-include = ["sn_calibration_baseline", "tvcalib", "nbjw_calib"]
+include = ["sn_calibration_baseline", "tvcalib", "nbjw_calib", "pnlcalib"]
```

`pnlcalib/` has the same layout as `nbjw_calib/` (`config`, `model`, `utils`, no `__init__.py`), and `nbjw_calib` imports correctly, so adding it to the same list should be enough.

**Workaround used:** put `plugins/calibration` on `sys.path` with a `.pth` file in the environment.

Checked on main @ 1c95834.
