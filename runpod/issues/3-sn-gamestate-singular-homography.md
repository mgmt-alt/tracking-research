**Title:** PnLCalib: a singular homography raises `LinAlgError` and ends the whole run

**Symptom**

On a 7,200-frame broadcast video (one camera, many midfield frames with few pitch lines), the calibration step fails on one frame and the whole pipeline stops, with no state saved:

```
File ".../sn_gamestate/calibration/pnlcalib.py", line 187, in process
    final_dict = self.cam.heuristic_voting_ground(refine_lines=self.refine_lines)
File ".../plugins/calibration/pnlcalib/utils/utils_calib.py", line 699, in heuristic_voting_ground
    H, ret = self.get_homography_from_ground_plane(use_ransac=use_ransac, inverse=True, ...)
File ".../plugins/calibration/pnlcalib/utils/utils_calib.py", line 666, in get_homography_from_ground_plane
    H_inv = np.linalg.inv(H)
numpy.linalg.LinAlgError: Singular matrix
```

**Cause**

`get_homography_from_ground_plane` inverts the estimated homography without checking it. A degenerate set of keypoints (for example, nearly collinear points) gives a singular `H`. `PnLCalib.process` already treats `final_dict is None` as a failed fit, and with `use_prev_homography` it reuses the last camera, but nothing turns this exception into that case.

**Patch** (in `sn_gamestate/calibration/pnlcalib.py`, `PnLCalib.process`)

```diff
-        final_dict = self.cam.heuristic_voting_ground(refine_lines=self.refine_lines)
+        try:
+            final_dict = self.cam.heuristic_voting_ground(refine_lines=self.refine_lines)
+        except np.linalg.LinAlgError:     # singular homography: treat as a failed fit
+            final_dict = None
```

Catching it inside `get_homography_from_ground_plane` (returning `None, False`) would be the deeper fix. That function lives in the vendored PnLCalib code, though, so the guard in `process` is the smaller change. With it, the full video completes; the frames concerned count as failed fits.

Checked on main @ 1c95834.
