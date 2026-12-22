**Title:** `VideoReader` returns the previous frame (`idx - 1`), so every module sees frame N-1 for image N

**Symptom**

With `ExternalVideo`, the image tracklab loads for `vid://file.mp4:N` is frame N-1, and images 0 and 1 are both frame 0. Checked against a straight `cv2.VideoCapture.read()` loop on a 1080p30 H.264 file:

| tracklab image | Pixel difference to frame 99 | Pixel difference to frame 100 |
|---|---|---|
| 100 | 0.00 | 6.02 |

Images 0 and 1 are identical (difference 0.00).

The detections a module produces for image N are therefore tied to frame N-1's pixels. That is harmless if every module reads through tracklab. It isn't harmless when detections or other per-frame data come from outside (precomputed detections, another detector, ground truth) indexed by the true frame number: every crop for re-id and OCR, and every calibration, is one frame off.

**Cause** (`tracklab/utils/cv2.py`, `VideoReader.__getitem__`)

```python
cap = cv2.VideoCapture(self.filename)
cap.set(cv2.CAP_PROP_POS_FRAMES, idx-1)
ret, image = cap.read()
```

`CAP_PROP_POS_FRAMES` is the 0-based index of the *next* frame to read, so setting it to `idx - 1` reads frame `idx - 1`. With `idx = 0` OpenCV clamps -1 to 0, which is why images 0 and 1 match.

**Patch**

```diff
-        cap.set(cv2.CAP_PROP_POS_FRAMES, idx-1)
+        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
```

The same code is on main @ 5767e86 (`tracklab/utils/cv2.py`, line 45).
