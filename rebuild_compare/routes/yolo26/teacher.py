"""Recreate the w75 reference training configuration on a trusted local split."""
from argparse import ArgumentParser

from rebuild_compare.paths import DATA, REPO, ROOT, prepare_work


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    prepare_work()
    import torch
    from ultralytics import YOLO

    from rebuild_compare.common import sha

    directory = ROOT / "teacher"
    config = DATA / "data.yaml"
    if not config.is_file():
        parser.error(f"Missing {config}. Run convert first.")
    if directory.exists():
        parser.error("Use a new RM_WORK directory for each training experiment")
    torch.manual_seed(0)
    model = YOLO(str(REPO / "yolo26n-pose_w75.yaml"), task="pose")
    model.train(
        data=str(config),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=640,
        device=args.device,
        workers=args.workers,
        cache=False,
        fraction=1.0,
        seed=0,
        deterministic=True,
        pretrained=False,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        cos_lr=True,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=min(3, args.epochs // 4),
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        nbs=64,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,
        degrees=5.0,
        translate=0.05,
        scale=0.35,
        shear=2.0,
        flipud=0,
        fliplr=0,
        mosaic=1,
        mixup=0.05,
        copy_paste=0,
        close_mosaic=min(15, args.epochs // 5),
        patience=0,
        plots=False,
        project=str(ROOT),
        name="teacher",
        exist_ok=False,
        verbose=False,
    )
    best = model.trainer.save_dir / "weights" / "best.pt"
    print("RM_TEACHER", best, "RM_TEACHER_SHA256", sha(best))


if __name__ == "__main__":
    main()
