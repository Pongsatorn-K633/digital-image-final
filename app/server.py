"""Stage 1 demo web app (local only).

    conda activate defect-detection
    python scripts/stage1_patchcore.py      # once: builds outputs/stage1/ (memory bank, tau, scores)
    python app/server.py                    # then open http://127.0.0.1:9000

The page walks through the three Stage-1 steps:
  1 FIT      the memory bank built from 41 normal cartons (load the saved one, or rebuild it live)
  2 TUNE     the thresholds: per carton, tau on 10 normal + 22 defect cartons (move it and watch the
             trade-off); per patch, the two box lines from the 10 tune normals (src/boxes.py)
  3 INSPECT  pick a test carton or upload a photo -> original, aligned, heat-map, score vs tau,
             and for a flagged carton the boxes + the crops that go on to Stage 2; for a labelled
             carton the hand labels too (found / missed) and which boxes hold no label (false boxes)
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import os
import sys
import threading
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from patchcore import PatchCore, heat_overlay  # noqa: E402  (imports Pillow before torchvision)
from boxes import box_settings, boxes_from_map  # noqa: E402
from box_eval import cover, iou, read_yolo_labels  # noqa: E402
from preprocess import find_carton, preprocess  # noqa: E402
from split import STAGE1_GROUPS, load_split, make_stage1_folders, stage1_group, stage1_path  # noqa: E402

import torch  # noqa: E402
from fastapi import FastAPI, File, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, Response  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

DATA = os.path.join(ROOT, "SKU1")
STAGE1 = os.path.join(ROOT, "data", "stage1")  # one folder per step (1_fit, 2_tune, 3_inference), see src/split.py
OUT = os.path.join(ROOT, "outputs", "stage1")
CACHE = os.path.join(ROOT, "outputs", "app_cache")
STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
MAX_UPLOAD = 40 * 1024 * 1024

ROWS = {r["image"]: r for r in load_split(os.path.join(ROOT, "splits", "split_seed42.csv"), DATA)}
make_stage1_folders(list(ROWS.values()), DATA, STAGE1)  # no-op when data/stage1/ is already complete
MODEL = PatchCore()
LOCK = threading.Lock()  # one GPU job at a time
STATE: dict = {"loaded": False, "tau": None, "heat_lo": None, "source": None, "box": None}
REBUILD: dict = {"running": False, "phase": "", "done": 0, "total": 0, "error": None, "seconds": None}


def _read_json(path, default):
    return json.load(open(path)) if os.path.exists(path) else default


def _read_scores() -> dict:
    path = os.path.join(OUT, "scores.csv")
    return {r["image"]: float(r["score"]) for r in csv.DictReader(open(path))} if os.path.exists(path) else {}


def load_saved():
    path = os.path.join(OUT, "stage1.pt")
    if not os.path.exists(path):
        return
    ckpt = MODEL.load(path)
    STATE.update(loaded=True, tau=float(ckpt["tau"]), heat_lo=float(ckpt["heat_lo"]),
                 source="saved file outputs/stage1/stage1.pt")
    maps_path = os.path.join(OUT, "maps.npz")
    if os.path.exists(maps_path):  # the per-patch box lines come from the tuning normals' patch maps
        maps = np.load(maps_path)
        STATE["box"] = box_settings([maps[s] for s, r in ROWS.items()
                                     if r["stage1_role"] == "tune" and r["label"] == "normal" and s in maps])


load_saved()
METRICS = _read_json(os.path.join(OUT, "metrics.json"), {})
SCORES = _read_scores()
BOX_EVAL = _read_json(os.path.join(OUT, "boxes", "eval_test_v1.json"), None)  # from scripts/eval_boxes.py --set test
LABELS: dict = {}  # hand-drawn boxes (aligned-carton pixels) for the defect cartons, data/labels/<set>/
for _set in ("tune", "test"):
    _d = os.path.join(ROOT, "data", "labels", _set)
    if os.path.isdir(_d):
        LABELS.update(read_yolo_labels(_d, ROWS)[0])


# ---- helpers --------------------------------------------------------------------------------
def bmp(stem: str) -> str:
    r = ROWS.get(stem)
    if r is None:  # only images listed in the split can be read (no free-form paths)
        raise HTTPException(404, f"unknown image {stem}")
    return stage1_path(r, STAGE1)


def jpg_bytes(img_bgr: np.ndarray, width: int, quality: int = 85) -> bytes:
    h, w = img_bgr.shape[:2]
    small = cv2.resize(img_bgr, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


def data_url(img_bgr: np.ndarray, width: int = 720) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(jpg_bytes(img_bgr, width)).decode()


def aligned(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.resize(preprocess(img_bgr), MODEL.input_size, interpolation=cv2.INTER_AREA)


def inspect(raw: np.ndarray, name: str, truth: str | None, source: str) -> dict:
    if not STATE["loaded"]:
        raise HTTPException(409, "No memory bank yet. Run step 1 first.")
    t0 = time.perf_counter()
    no_carton = HTTPException(422, "No carton found in this photo. Stage 1 expects the top view of a SKU1 carton.")
    try:
        _, (w, h), _ = find_carton(raw)
        full = preprocess(raw)  # 2176 x 1488: the box coordinates and the crops
        a = cv2.resize(full, MODEL.input_size, interpolation=cv2.INTER_AREA)
    except Exception:
        raise no_carton
    # SKU1 cartons fill ~65 % of the frame with a long/short side ratio of ~1.46
    if w * h < 0.25 * raw.shape[0] * raw.shape[1] or not 1.2 <= w / max(h, 1) <= 1.8:
        raise no_carton
    t1 = time.perf_counter()
    with LOCK:
        score, amap = MODEL.predict(a)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    t2 = time.perf_counter()
    tau = STATE["tau"]
    heat = cv2.cvtColor(heat_overlay(a, amap, STATE["heat_lo"], tau, tau), cv2.COLOR_RGB2BGR)
    # boxes are always computed; the page shows them only while score >= the current tau
    cfg, boxes = STATE["box"], []
    if cfg:
        t3 = time.perf_counter()
        for b in boxes_from_map(amap, cfg["seed"], cfg["grow"], cfg["merge_px"]):
            pad = max(24, round(0.15 * max(b["w"], b["h"])))
            c = full[max(b["y"] - pad, 0):b["y"] + b["h"] + pad, max(b["x"] - pad, 0):b["x"] + b["w"] + pad]
            boxes.append(dict(b, crop=data_url(c, min(240, c.shape[1]))))
        t_box = time.perf_counter() - t3
    # hand labels (known cartons only), matched as in src/box_eval.py: a label is found when half of it lies
    # inside one box; a box is real when it overlaps a label (IoU >= 0.3) or holds half of one
    labels = None
    if name in LABELS and source != "your upload":
        gts = LABELS[name]
        labels = [dict(x=g["x"], y=g["y"], w=g["w"], h=g["h"], name=g["name"],
                       found=any(cover(g, b) >= 0.5 for b in boxes)) for g in gts]
        for b in boxes:
            b["real"] = any(iou(b, g) >= 0.3 or cover(g, b) >= 0.5 for g in gts)
    return dict(name=name, source=source, truth=truth, score=score, tau_outline=tau,
                seconds=dict(preprocess=t1 - t0, model=t2 - t1, boxes=t_box if cfg else None),
                boxes=boxes, labels=labels,
                box_rule=cfg and {k: cfg[k] for k in ("seed", "grow", "merge_px", "seed_pct", "grow_pct")},
                size=[full.shape[1], full.shape[0]],
                images=dict(original=data_url(raw, 640), aligned=data_url(a), heat=data_url(heat)))


# ---- app ------------------------------------------------------------------------------------
app = FastAPI(title="Stage 1 demo: PatchCore")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC, "index.html"))


@app.get("/api/state")
def state():
    rows = list(ROWS.values())
    pick = lambda role: [r for r in rows if r["stage1_role"] == role]  # noqa: E731
    point = lambda r: dict(image=r["image"], folder=stage1_group(r), label=r["label"], score=SCORES.get(r["image"]))  # noqa: E731
    return dict(
        loaded=STATE["loaded"], source=STATE["source"], tau=STATE["tau"], tau_saved=METRICS.get("tau"),
        data_dir=os.path.relpath(STAGE1, ROOT).replace(os.sep, "/"), groups=list(STAGE1_GROUPS.values()),
        fit=dict(images=[r["image"] for r in pick("fit")], n_vectors=METRICS.get("n_fit_vectors"),
                 bank=METRICS.get("memory_bank"), bank_mb=METRICS.get("memory_bank_mb"),
                 patch_grid=METRICS.get("patch_grid"), input_size=METRICS.get("input_size"),
                 fit_seconds=(METRICS.get("seconds") or {}).get("fit_total"),
                 device=METRICS.get("device")),
        tune=[point(r) for r in pick("tune")],
        test=[point(r) for r in pick("test")],
        test_metrics=METRICS.get("test"),
        box_test=BOX_EVAL and {k: BOX_EVAL.get(k) for k in (
            "n_defect_cartons", "n_normal_cartons", "n_labels", "n_boxes", "found", "precision",
            "false_boxes_per_defect_carton", "false_boxes_per_normal_carton", "per_class")},
        box=STATE["box"] and {k: STATE["box"][k] for k in ("seed", "grow", "merge_px", "seed_pct", "grow_pct")},
        rebuild=REBUILD,
    )


def thumb_path(stem: str, kind: str, w: int) -> str:
    """Small JPEG of a dataset image, cached in outputs/app_cache/."""
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"{stem}_{kind}_{w}.jpg")
    if not os.path.exists(path):
        img = cv2.imread(bmp(stem))
        if kind == "aligned":
            img = preprocess(img)
        tmp = f"{path}.{threading.get_ident()}.tmp"
        with open(tmp, "wb") as f:
            f.write(jpg_bytes(img, w, 82))
        os.replace(tmp, path)
    return path


@app.get("/api/thumb/{stem}")
def thumb(stem: str, kind: str = "raw", w: int = 240):
    if kind not in ("raw", "aligned") or not 64 <= w <= 800:
        raise HTTPException(400, "kind must be raw|aligned and 64 <= w <= 800")
    return Response(open(thumb_path(stem, kind, w), "rb").read(), media_type="image/jpeg",
                    headers={"Cache-Control": "public, max-age=86400"})


def _warm_up():
    """Run once at start-up: CUDA kernels + the thumbnails the page shows first."""
    if STATE["loaded"]:
        with LOCK:
            MODEL.predict(np.full((MODEL.input_size[1], MODEL.input_size[0], 3), 128, np.uint8))
    for r in ROWS.values():
        if r["stage1_role"] == "fit":
            thumb_path(r["image"], "aligned", 200)
        elif r["stage1_role"] == "test":
            thumb_path(r["image"], "raw", 160)


threading.Thread(target=_warm_up, daemon=True).start()


@app.post("/api/inspect/{stem}")
def inspect_known(stem: str):
    r = ROWS.get(stem)
    if r is None:
        raise HTTPException(404, f"unknown image {stem}")
    return inspect(cv2.imread(bmp(stem)), stem, r["label"], stage1_group(r))


@app.post("/api/inspect-upload")
async def inspect_upload(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "File is larger than 40 MB.")
    raw = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if raw is None:
        raise HTTPException(415, "Could not read this file as an image (use BMP, PNG or JPG).")
    return inspect(raw, file.filename or "upload", None, "your upload")


def _rebuild_job():
    try:
        fit = [r for r in ROWS.values() if r["stage1_role"] == "fit"]
        tune = [r for r in ROWS.values() if r["stage1_role"] == "tune"]
        t0 = time.perf_counter()
        REBUILD.update(phase="Aligning the 41 normal cartons", done=0, total=len(fit))
        imgs = []
        for r in fit:
            imgs.append(aligned(cv2.imread(bmp(r["image"]))))
            REBUILD["done"] += 1
        with LOCK:
            REBUILD.update(phase="Turning every patch into a vector and keeping the 10 % most different (about a minute)",
                           done=0, total=0)
            MODEL.fit(imgs)  # the old bank stays in place until the new one is ready
            del imgs
            REBUILD.update(phase="Scoring the 32 tuning cartons to place τ", done=0, total=len(tune))
            scores, maps = [], []
            for r in tune:
                s, m = MODEL.predict(aligned(cv2.imread(bmp(r["image"]))))
                scores.append(s)
                maps.append((r, m))
                REBUILD["done"] += 1
            y = np.array([0 if r["label"] == "normal" else 1 for r in tune])
            s = np.array(scores)
            lo_d, hi_n = s[y == 1].min(), s[y == 0].max()
            tau = float((lo_d + hi_n) / 2) if lo_d > hi_n else float(lo_d)
            normal_patches = np.concatenate([m.ravel() for r, m in maps if r["label"] == "normal"])
            for r, sc in zip(tune, scores):
                SCORES[r["image"]] = sc
            STATE.update(loaded=True, tau=tau, heat_lo=float(np.percentile(normal_patches, 99)),
                         box=box_settings([m for r, m in maps if r["label"] == "normal"]),
                         source="rebuilt just now (in memory; the saved file is unchanged)")
        REBUILD.update(phase="Done", seconds=time.perf_counter() - t0)
    except Exception as e:  # shown in the page
        REBUILD.update(error=f"{type(e).__name__}: {e}")
    finally:
        REBUILD["running"] = False


@app.post("/api/rebuild")
def rebuild():
    if REBUILD["running"]:
        raise HTTPException(409, "A rebuild is already running.")
    REBUILD.update(running=True, phase="Starting", done=0, total=0, error=None, seconds=None)
    threading.Thread(target=_rebuild_job, daemon=True).start()
    return REBUILD


@app.get("/api/rebuild")
def rebuild_status():
    return REBUILD


if __name__ == "__main__":
    import uvicorn
    ap = argparse.ArgumentParser(description="Stage 1 demo web app")
    ap.add_argument("--host", default="127.0.0.1", help="127.0.0.1 = this computer only")
    ap.add_argument("--port", type=int, default=9000)
    a = ap.parse_args()
    if not STATE["loaded"]:
        print("Note: outputs/stage1/stage1.pt not found. Run `python scripts/stage1_patchcore.py` first, "
              "or press 'Rebuild' in step 1.")
    print(f"Stage 1 demo: open http://{a.host}:{a.port}")
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")
