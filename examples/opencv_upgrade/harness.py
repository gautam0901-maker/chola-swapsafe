"""Example harness: does switching OpenCV versions (or builds) change my image-processing results?

Typical uses
  * OpenCV 4.x -> 5.x upgrade
  * your own build / an unofficial wheel  vs  the official wheel
  * the same version on two machines (x64 vs ARM64)
  * determinism: record twice in the SAME environment -> must be 0 changes

    # environment A (e.g. opencv-python 4.14)
    swapsafe record examples/opencv_upgrade/harness.py -o cv_old.jsonl
    # environment B (e.g. opencv-python 5.1)
    swapsafe record examples/opencv_upgrade/harness.py -o cv_new.jsonl
    swapsafe diff cv_old.jsonl cv_new.jsonl --max-change-rate 0.05 --atol 1

--atol 1 lets uint8 pixel values differ by 1 (rounding); use --atol 0 to see every difference.
Set SWAPSAFE_CV_THREADS=1 to force single-threaded OpenCV (useful for determinism checks).

The test images are generated from fixed seeds (gradients, shapes, noise), so every
environment gets exactly the same input pixels. To use your own images instead, set
SWAPSAFE_CV_IMAGES to a folder of .png/.jpg files.
"""

import glob
import os

import cv2
import numpy as np

PACKAGES = ["opencv-python", "opencv-python-headless", "opencv-contrib-python", "numpy"]

if os.environ.get("SWAPSAFE_CV_THREADS"):
    cv2.setNumThreads(int(os.environ["SWAPSAFE_CV_THREADS"]))

SIZE = 64


def info():
    """Saved in the .meta.json file: which OpenCV build produced the results."""
    lines = cv2.getBuildInformation().splitlines()
    keep = ("General configuration", "Version control", "Platform", "Host", "Target", "CPU/HW",
            "Baseline", "Dispatched", "Parallel framework", "Compiler", "C++ Compiler", "Lapack")
    return {"cv2_version": cv2.__version__, "threads": cv2.getNumThreads(),
            "build": [ln.strip() for ln in lines if any(k in ln for k in keep)][:40]}


def _synthetic(seed):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:SIZE, 0:SIZE]
    img = np.zeros((SIZE, SIZE, 3), np.float64)
    img[..., 0] = 255 * x / SIZE
    img[..., 1] = 255 * y / SIZE
    img[..., 2] = 128 + 100 * np.sin((x + y + seed * 7) / 6)
    for _ in range(3):  # rectangles and discs (pure numpy, independent of OpenCV drawing)
        c = rng.integers(0, 256, 3)
        x0, y0 = rng.integers(0, SIZE - 16, 2)
        img[y0:y0 + rng.integers(6, 16), x0:x0 + rng.integers(6, 16)] = c
        cx, cy, r = rng.integers(10, SIZE - 10, 2).tolist() + [int(rng.integers(4, 10))]
        img[(x - cx) ** 2 + (y - cy) ** 2 <= r * r] = rng.integers(0, 256, 3)
    img += rng.normal(0, 8, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def _images():
    folder = os.environ.get("SWAPSAFE_CV_IMAGES")
    if folder:
        paths = sorted(glob.glob(os.path.join(folder, "*.png")) + glob.glob(os.path.join(folder, "*.jpg")))
        return {os.path.basename(p): ("file", p) for p in paths}
    return {f"synthetic{s}": ("seed", s) for s in range(8)}


def _load(src):
    kind, v = src
    return _synthetic(v) if kind == "seed" else cv2.imread(v, cv2.IMREAD_COLOR)


def _gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _contours(img):
    _, bw = cv2.threshold(_gray(img), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cs = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    return {"count": len(cs), "areas": sorted(round(float(cv2.contourArea(c)), 3) for c in cs)}


def _kmeans(img):
    cv2.setRNGSeed(42)
    data = img.reshape(-1, 3).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    compact, _, centers = cv2.kmeans(data, 4, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    return {"compactness": round(float(compact), 1),
            "centers": sorted(np.round(centers, 2).tolist())}


def _orb(img):
    kps = cv2.ORB_create(nfeatures=50).detect(_gray(img), None)
    pts = sorted((round(k.pt[0], 2), round(k.pt[1], 2)) for k in kps)
    return {"count": len(kps), "points": [list(p) for p in pts[:20]]}


def _corners(img):
    c = cv2.goodFeaturesToTrack(_gray(img), maxCorners=20, qualityLevel=0.01, minDistance=5)
    return [] if c is None else sorted(np.round(c.reshape(-1, 2), 2).tolist())


def _components(img):
    _, bw = cv2.threshold(_gray(img), 127, 255, cv2.THRESH_BINARY)
    n, _, st, _ = cv2.connectedComponentsWithStats(bw)
    return {"n": int(n), "areas": sorted(st[:, cv2.CC_STAT_AREA].tolist())}


def _match(img):
    g = _gray(img)
    res = cv2.matchTemplate(g, g[20:36, 20:36], cv2.TM_CCOEFF_NORMED)
    _, mx, _, loc = cv2.minMaxLoc(res)
    return {"max": round(float(mx), 6), "loc": list(loc)}


_ROT = cv2.getRotationMatrix2D((SIZE / 2, SIZE / 2), 17, 0.9)
_PERSP = cv2.getPerspectiveTransform(
    np.float32([[0, 0], [63, 0], [63, 63], [0, 63]]), np.float32([[4, 2], [60, 6], [58, 61], [2, 57]]))

OPS = {
    "resize_nearest": lambda im: cv2.resize(im, (37, 41), interpolation=cv2.INTER_NEAREST),
    "resize_linear": lambda im: cv2.resize(im, (37, 41), interpolation=cv2.INTER_LINEAR),
    "resize_cubic": lambda im: cv2.resize(im, (91, 77), interpolation=cv2.INTER_CUBIC),
    "resize_area": lambda im: cv2.resize(im, (23, 29), interpolation=cv2.INTER_AREA),
    "resize_lanczos": lambda im: cv2.resize(im, (91, 77), interpolation=cv2.INTER_LANCZOS4),
    "gray": _gray,
    "hsv": lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2HSV),
    "lab": lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2LAB),
    "yuv": lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2YUV),
    "gaussian_blur": lambda im: cv2.GaussianBlur(im, (5, 5), 1.2),
    "median_blur": lambda im: cv2.medianBlur(im, 5),
    "bilateral": lambda im: cv2.bilateralFilter(im, 7, 50, 50),
    "box_filter": lambda im: cv2.blur(im, (3, 3)),
    "filter2d_sharpen": lambda im: cv2.filter2D(im, -1, np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], np.float32)),
    "sobel_x": lambda im: cv2.Sobel(_gray(im), cv2.CV_32F, 1, 0, ksize=3),
    "laplacian": lambda im: cv2.Laplacian(_gray(im), cv2.CV_32F),
    "canny": lambda im: cv2.Canny(_gray(im), 50, 150),
    "otsu": lambda im: cv2.threshold(_gray(im), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU),
    "adaptive_threshold": lambda im: cv2.adaptiveThreshold(_gray(im), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                                           cv2.THRESH_BINARY, 11, 2),
    "erode": lambda im: cv2.erode(im, np.ones((3, 3), np.uint8)),
    "morph_open": lambda im: cv2.morphologyEx(im, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)),
    "equalize_hist": lambda im: cv2.equalizeHist(_gray(im)),
    "clahe": lambda im: cv2.createCLAHE(2.0, (8, 8)).apply(_gray(im)),
    "hist_gray": lambda im: cv2.calcHist([_gray(im)], [0], None, [32], [0, 256]).ravel(),
    "warp_affine": lambda im: cv2.warpAffine(im, _ROT, (SIZE, SIZE), flags=cv2.INTER_LINEAR),
    "warp_perspective": lambda im: cv2.warpPerspective(im, _PERSP, (SIZE, SIZE)),
    "pyr_down": cv2.pyrDown,
    "pyr_up": cv2.pyrUp,
    "distance_transform": lambda im: cv2.distanceTransform(
        cv2.threshold(_gray(im), 127, 255, cv2.THRESH_BINARY)[1], cv2.DIST_L2, 3),
    "contours": _contours,
    "components": _components,
    "corners": _corners,
    "orb_keypoints": _orb,
    "kmeans": _kmeans,
    "match_template": _match,
    "psnr_blur": lambda im: round(float(cv2.PSNR(im, cv2.GaussianBlur(im, (3, 3), 0))), 6),
}


def cases():
    imgs = _images()
    return {f"{op}/{name}": (op, src) for op in OPS for name, src in imgs.items()}


def run(x):
    op, src = x
    return OPS[op](_load(src))
