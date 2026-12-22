**Comment on PR #37** ("calibration: use .iloc[0] so positional access works under pandas 2.x")

Confirming this on current main (1c95834) with `ExternalVideo` and `modules/calibration=pnlcalib`. On a 7,200-frame video, the run reached the calibration step after about an hour of detection, re-id, tracking and pitch keypoints, then stopped with:

```
File ".../sn_gamestate/calibration/pnlcalib.py", line 183, in process
    keypoints = metadatas["keypoints"][0]
...
KeyError: 0
```

Nothing was saved, because the tracker state is only written at the end of the run. Applying the change in this PR to `pnlcalib.py` (`["keypoints"].iloc[0]`, `["lines_det"].iloc[0]`) fixed it, and the full run then completed. It would be good to see this merged.
