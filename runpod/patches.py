"""Fixes to sn-gamestate (main @ 1c95834, 2026-05-02) found running it on the NPL excerpt.
Applied by setup.sh; idempotent.

    python patches.py /workspace/repos/sn-gamestate

1. PnLCalib.process reads metadatas["keypoints"][0] and ["lines_det"][0]: a label lookup
   that works only for frame 0. The first row (.iloc[0]) is meant.
2. PnLCalib.process doesn't catch a singular homography (numpy LinAlgError from
   np.linalg.inv in pnlcalib/utils/utils_calib.py), which stops the whole run. It is
   treated as a failed fit, as PnLCalib does when no camera is found.
"""
from __future__ import annotations

import sys
from pathlib import Path

root = Path(sys.argv[1])
p = root / "sn_gamestate/calibration/pnlcalib.py"
s = p.read_text(encoding="utf-8")
s = s.replace('metadatas["keypoints"][0]', 'metadatas["keypoints"].iloc[0]')
s = s.replace('metadatas["lines_det"][0]', 'metadatas["lines_det"].iloc[0]')
old = "        final_dict = self.cam.heuristic_voting_ground(refine_lines=self.refine_lines)\n"
new = ("        try:\n"
       "            final_dict = self.cam.heuristic_voting_ground(refine_lines=self.refine_lines)\n"
       "        except np.linalg.LinAlgError:     # singular homography: a failed fit\n"
       "            final_dict = None\n")
if "except np.linalg.LinAlgError" not in s:
    assert s.count(old) == 1, "PnLCalib.process changed upstream; check the patch"
    s = s.replace(old, new)
if "import numpy as np" not in s:
    s = "import numpy as np\n" + s
p.write_text(s, encoding="utf-8")
print("patched", p)

# 3. NBJW_Calib.process has the same label lookup (metadatas["keypoints"][0]) and no guard
#    against a failed homography. It also reads only the first frame of each batch, so it
#    is run with modules.calibration.batch_size=1 (run_compare.sh).
p = root / "sn_gamestate/calibration/nbjw_calib.py"
s = p.read_text(encoding="utf-8")
s = s.replace('predictions = metadatas["keypoints"][0]', 'predictions = metadatas["keypoints"].iloc[0]')
old = ("        self.cam.update(predictions)\n"
       "        h = self.cam.get_homography_from_ground_plane(use_ransac=50, inverse=True)\n")
new = ("        try:\n"
       "            self.cam.update(predictions)\n"
       "            h = self.cam.get_homography_from_ground_plane(use_ransac=50, inverse=True)\n"
       "            voted = self.cam.heuristic_voting()[\"cam_params\"] if h is not None else None\n"
       "        except (np.linalg.LinAlgError, ValueError, TypeError):     # a failed fit\n"
       "            h, voted = None, None\n")
if "voted = self.cam.heuristic_voting()" not in s:
    assert s.count(old) == 1, "NBJW_Calib.process changed upstream; check the patch"
    s = s.replace(old, new)
    s = s.replace('camera_predictions = self.cam.heuristic_voting()["cam_params"]', "camera_predictions = voted")
    s = s.replace("camera_predictions = self.cam.heuristic_voting()['cam_params']", "camera_predictions = voted")
if "import numpy as np" not in s:
    s = "import numpy as np\n" + s
p.write_text(s, encoding="utf-8")
print("patched", p)
