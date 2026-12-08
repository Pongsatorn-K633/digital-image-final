"""Command line entry point: train | eval | predict."""
from __future__ import annotations

import argparse
import dataclasses
import json
import warnings
from pathlib import Path

from .balance import make_augmented_normals
from .classifier import save_model
from .config import Config, ModelConfig
from .data import build_index
from .evaluate import evaluate_oof, format_report, per_fold
from .features import build_matrix, embed
from .inference import list_images, predict_paths
from .metrics import best_threshold
from .train import cross_validate, fit_final


def _config(args) -> Config:
    cfg = Config()
    model = dataclasses.replace(cfg.model, backbone=args.backbone,
                                use_winclip_scores=args.winclip_scores, C=args.C)
    train = dataclasses.replace(cfg.train, n_folds=args.folds, seed=args.seed, balance=args.balance,
                                aug_per_image=args.aug_per_image, oversample=not args.no_oversample)
    if args.out_dir:
        out = Path(args.out_dir).resolve()
        train = dataclasses.replace(train, out_dir=out, aug_dir=out / "augmented_normals")
    return dataclasses.replace(cfg, model=model, train=train)


def _cv(cfg: Config):
    index = build_index(cfg.data)
    print(f"{len(index)} crops, {index['source'].nunique()} sources, "
          f"defect={int(index['label'].sum())}, normal={int((index['label'] == 0).sum())}")
    X = build_matrix(index, cfg)
    aug = None
    if cfg.train.balance:
        aidx = make_augmented_normals(index, cfg.train.aug_dir, cfg.train.aug_per_image, cfg.train.seed)
        Xaug = embed(aidx, cfg.model, cfg.train.cache_dir)
        if cfg.model.use_winclip_scores:
            raise SystemExit("--balance cannot be combined with --winclip-scores (augmented crops have no WinCLIP scores)")
        aug = (Xaug, aidx)
        print(f"balancing: {len(aidx)} augmented normal crops ({cfg.train.aug_per_image}/normal crop, "
              f"oversample={cfg.train.oversample}) added to training folds only")
    oof = cross_validate(X, index, cfg, aug)
    return index, X, oof, aug


def cmd_eval(args) -> None:
    cfg = _config(args)
    _, _, oof, _ = _cv(cfg)
    thr = best_threshold(oof["label"].to_numpy(), oof["prob"].to_numpy())
    print(f"tuned threshold on OOF = {thr:.3f}")
    thresholds = [0.5, thr] + ([args.threshold] if args.threshold is not None else [])
    for t in thresholds:
        print(f"--- threshold {t:.3f}\n{format_report(evaluate_oof(oof, t))}")
    print(per_fold(oof, thr).round(3).to_string(index=False))


def cmd_train(args) -> None:
    cfg = _config(args)
    index, X, oof, aug = _cv(cfg)
    tuned = best_threshold(oof["label"].to_numpy(), oof["prob"].to_numpy())
    thr = args.threshold if args.threshold is not None else tuned
    print(f"tuned threshold = {tuned:.3f}; using {thr:.3f}")
    report = evaluate_oof(oof, thr)
    print(format_report(report))
    out = cfg.train.out_dir
    out.mkdir(parents=True, exist_ok=True)
    oof.drop(columns="path").to_csv(out / "oof_predictions.csv", index=False)
    per_fold(oof, thr).to_csv(out / "per_fold_metrics.csv", index=False)
    (out / "cv_report.json").write_text(json.dumps(report, indent=2))
    head = fit_final(X, index["label"].to_numpy(), cfg, aug, index)
    save_model(head, cfg.model, thr, out / "model.joblib")
    print(f"saved -> {out}")


def cmd_predict(args) -> None:
    paths = list_images(Path(args.target))
    df = predict_paths(paths, Path(args.model), threshold=args.threshold)
    print(df.to_string(index=False))
    if args.out:
        df.to_csv(args.out, index=False)


def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    ap = argparse.ArgumentParser(prog="defect_clf")
    sub = ap.add_subparsers(required=True)
    for name, fn in (("train", cmd_train), ("eval", cmd_eval)):
        p = sub.add_parser(name)
        p.add_argument("--backbone", default=ModelConfig.backbone)
        p.add_argument("--winclip-scores", action="store_true")
        p.add_argument("--C", type=float, default=ModelConfig.C)
        p.add_argument("--folds", type=int, default=5)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--balance", action="store_true",
                       help="balance training folds: rotate/flip augment normals, then random-oversample the rest")
        p.add_argument("--aug-per-image", type=int, default=3, choices=range(1, 8), metavar="1-7",
                       help="rotate/flip copies per normal crop (default 3)")
        p.add_argument("--no-oversample", action="store_true", help="augment only, skip random oversampling")
        p.add_argument("--out-dir", default=None, help="write model/reports here (default: defect_classifier/outputs)")
        p.add_argument("--threshold", type=float, default=None,
                       help="train: store this threshold instead of the tuned one; eval: also report at this value")
        p.set_defaults(fn=fn)
    p = sub.add_parser("predict")
    p.add_argument("target", help="image file or folder")
    p.add_argument("--model", default=str(Config().train.out_dir / "model.joblib"))
    p.add_argument("--out")
    p.add_argument("--threshold", type=float, default=None,
                   help="override the threshold saved in the model")
    p.set_defaults(fn=cmd_predict)
    args = ap.parse_args()
    args.fn(args)
