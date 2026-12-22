**Title:** `VideoReader` reopens and seeks the video for every frame: about 1 s a frame on normal H.264

**Symptom**

Running sn-gamestate on a 4-minute 1080p30 video (7,200 frames) through `ExternalVideo` is dominated by frame loading. The GPU sits idle while data-loader workers decode, and the time grows with every module that reads images (detector, re-id, tracker, pitch, calibration, jersey OCR).

Measured with tracklab's reader logic:

| File | Time per frame |
|---|---|
| Normal H.264 (keyframe every ~250 frames) | 1.17 s, CPU laptop |
| Re-encoded all-intra (`-g 1`) | 0.16 s, 64-core pod; the cost of opening the 756 MB file each time |

That is roughly 2.3 h, or 20 min, per module per pass over 7,200 frames.

**Cause** (`tracklab/utils/cv2.py`)

```python
def __getitem__(self, idx):
    cap = cv2.VideoCapture(self.filename)   # opened for every frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx-1) # seek: decodes from the previous keyframe
    ret, image = cap.read()
    cap.release()
```

`cv2_load_image`'s `lru_cache(maxsize=32)` doesn't help across modules.

**Patch:** keep one capture per process, and only seek when frames aren't requested in order (this also fixes the off-by-one in the separate issue):

```python
class VideoReader:
    def __init__(self):
        self.filename, self.cap, self.pos, self.pid = None, None, -1, None

    def set_filename(self, filename):
        if filename != self.filename:
            self.filename, self.cap = filename, None

    def __getitem__(self, idx):
        if self.cap is None or self.pid != os.getpid():   # data-loader workers are forked
            self.cap, self.pos, self.pid = cv2.VideoCapture(self.filename), 0, os.getpid()
        if idx != self.pos:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, image = self.cap.read()
        assert ok, "Read past the end of the video file"
        self.pos = idx + 1
        return image
```

With this, reads go at about 280 frames/s in order and about 17 frames/s scattered, on the all-intra file. Output was checked frame by frame against a straight read.

The same code is on main @ 5767e86.
