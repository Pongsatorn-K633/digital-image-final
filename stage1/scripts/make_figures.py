"""Generate the dataset / preprocessing figures used in project.md and the slides.

Usage:  python scripts/make_figures.py            (run from the repo root)
Output: docs/figures/*.jpg
"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from preprocess import align_carton, find_carton, flat_field  # noqa: E402

DATA = os.path.join(ROOT, "SKU1")
OUT = os.path.join(ROOT, "docs", "figures")
JPG = [cv2.IMWRITE_JPEG_QUALITY, 90]


def load(folder: str, idx: int) -> np.ndarray:
    return cv2.imread(os.path.join(DATA, f"Cam2 {folder}", f"C2__{idx}.bmp"))


def save(name: str, img: np.ndarray, width: int | None = None) -> None:
    if width and img.shape[1] != width:
        img = cv2.resize(img, (width, int(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(OUT, name), img, JPG)


def crop(img: np.ndarray, cx: int, cy: int, r: int = 220) -> np.ndarray:
    H, W = img.shape[:2]
    x0, y0 = max(0, cx - r), max(0, cy - r)
    return img[y0:min(H, cy + r), x0:min(W, cx + r)]


def main() -> None:
    os.makedirs(OUT, exist_ok=True)

    # 1) Raw samples from each folder
    for folder, idx in [("Normal", 101), ("Defect", 1780), ("Test", 2030)]:
        save(f"sample_{folder.lower()}.jpg", load(folder, idx), 900)

    # 2) Defect-type close-ups (coordinates in the aligned 2176x1488 frame)
    aligned = {k: flat_field(align_carton(load(f, k))) for f, k in
               [("Defect", 1780), ("Defect", 1791), ("Test", 2030), ("Normal", 101)]}
    close_ups = {
        "type_ink_mark": (1780, 1088, 278),
        "type_scratch": (1780, 1580, 1162),
        "type_peel_scuff": (2030, 646, 1138),
        "type_tear_slit": (1791, 850, 1274),
        "type_dent_crush": (1791, 1258, 204),
        "normal_tape_variation": (101, 1002, 816),
    }
    for name, (k, cx, cy) in close_ups.items():
        save(f"{name}.jpg", crop(aligned[k], cx, cy), 360)

    # 3) Preprocessing before / after (box 136 is one of the most tilted normals)
    raw = load("Normal", 136)
    (cx, cy), (w, h), tilt = find_carton(raw)
    vis = raw.copy()
    pts = cv2.boxPoints(((cx, cy), (w, h), tilt)).astype(np.int32)
    cv2.polylines(vis, [pts], True, (0, 255, 0), 12)
    save("prep_1_raw_detect.jpg", vis, 900)
    al = align_carton(raw)
    save("prep_2_aligned.jpg", al, 900)
    ff = flat_field(al)
    save("prep_3_flatfield.jpg", ff, 900)
    tl = ff.copy()
    for x in range(0, tl.shape[1], 448):
        cv2.line(tl, (x, 0), (x, tl.shape[0]), (255, 255, 255), 6)
    for y in range(0, tl.shape[0], 448):
        cv2.line(tl, (0, y), (tl.shape[1], y), (255, 255, 255), 6)
    save("prep_4_tiles.jpg", tl, 900)

    # Lighting profile: L channel along the horizontal centre line, before vs after
    def l_row(img):
        L = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
        band = L[int(L.shape[0] * 0.70):int(L.shape[0] * 0.80)]  # plain cardboard band below the tape
        return band.mean(axis=0)
    before, after = l_row(al), l_row(ff)
    np.savetxt(os.path.join(OUT, "lighting_profile.csv"),
               np.stack([np.arange(len(before)), before, after], 1)[::32], delimiter=",",
               header="x,L_before,L_after", comments="", fmt="%.1f")
    # 4) Thumbnails for the pipeline diagrams: test 2030 through the pipeline + aligned normals
    t = aligned[2030]
    save("pipe_test_aligned.jpg", t, 600)
    tl = t.copy()
    H, W = tl.shape[:2]
    for j, y in enumerate(np.linspace(0, H - 640, 3).astype(int)):      # 4 x 3 = 12 overlapping 640-px tiles
        for i, x in enumerate(np.linspace(0, W - 640, 4).astype(int)):
            col = (255, 255, 255) if (i + j) % 2 == 0 else (0, 215, 255)
            cv2.rectangle(tl, (int(x) + 8, int(y) + 8), (int(x) + 632, int(y) + 632), col, 14)
    save("pipe_test_tiles.jpg", tl, 600)
    for k in (101, 136, 103):
        img = aligned[k] if k in aligned else flat_field(align_carton(load("Normal", k)))
        save(f"pipe_normal_{k}.jpg", img, 400)
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
