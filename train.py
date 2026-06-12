"""
ray.data   — distributed image loading and preprocessing
ray.train  — multi-worker distributed training (TorchTrainer)
"""

import argparse
import glob
import os

import ray
import ray.data
import torch
import torch.nn.functional as F
from ray import train
from ray.train import ScalingConfig, Checkpoint, RunConfig
from ray.train.torch import TorchTrainer
from torchvision.utils import make_grid, save_image

from configs.config import FlowerConfig
from utils.ddpm_utils import DDPM, get_context_mask, sample_w
from utils.UNet_utils import UNet


# ray.data — build dataset
def build_ray_dataset(cfg: FlowerConfig) -> ray.data.Dataset:
    """
    Scans image folders and returns a Ray Dataset of {path, label} records.
    Ray distributes reading and preprocessing across all available CPUs.
    Validates each image during scanning.
    """
    import numpy as np
    from PIL import Image
    
    def validate_image(path: str) -> bool:
        """Check if image is loadable and can be converted to RGB."""
        try:
            img = Image.open(path)
            img.convert("RGB")  # Test conversion
            return True
        except Exception as e:
            print(f"[validate_image] SKIP {path}: {e}")
            return False
    
    records = []
    skipped = 0
    for label_idx, label in enumerate(cfg.data_labels):
        paths = (
            glob.glob(os.path.join(cfg.data_dir, label, "*.jpg"))
            + glob.glob(os.path.join(cfg.data_dir, label, "*.png"))
        )
        for p in paths:
            if validate_image(p):
                records.append({"path": p, "label": label_idx})
            else:
                skipped += 1

    if not records:
        raise FileNotFoundError(
            f"No valid images found under {cfg.data_dir}\n"
            "Expected layout:  data/cropped_flowers/<class>/*.jpg"
        )

    ds = ray.data.from_items(records)
    print(f"[ray.data] {ds.count()} images | {len(cfg.data_labels)} classes (skipped {skipped} invalid images)")
    return ds


def preprocess_batch(batch: dict, img_size: int) -> dict:
    """
    Runs inside Ray workers.
    Loads images, converts to RGB, resizes to (img_size, img_size), normalizes to [-1, 1].
    
    Ensures final tensor shape: (B, C, H, W) = (B, 3, img_size, img_size)
    """
    import numpy as np
    from PIL import Image
    import torchvision.transforms as T

    tfm = T.Compose([
        T.Resize((img_size, img_size), interpolation=Image.Resampling.BILINEAR),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Lambda(lambda t: (t * 2) - 1),
    ])

    images, labels = [], []
    for path, label in zip(batch["path"], batch["label"]):
        img = Image.open(path).convert("RGB")
        images.append(tfm(img).numpy())
        labels.append(label)

    return {
        "image": np.stack(images).astype("float32"),
        "label": np.array(labels, dtype="int64"),
    }


# ray.train — training loop (runs on every worker)
def train_loop_per_worker(config: dict):
    """
    Ray spawns this function on each worker process.
    Workers communicate gradients automatically via DDP.
    """
    import torchvision.transforms as T

    lr          = config["lr"]
    epochs      = config["epochs"]
    batch_size  = config["batch_size"]
    T_steps     = config["T_steps"]
    down_chs    = tuple(config["down_chs"])
    c_drop_prob = config["c_drop_prob"]
    img_size    = config["img_size"]
    img_ch      = config["img_ch"]
    n_classes   = config["n_classes"]
    save_dir    = config["save_dir"]

    os.makedirs(save_dir, exist_ok=True)

    device = train.torch.get_device()

    B    = torch.linspace(0.0001, 0.02, T_steps).to(device)
    ddpm = DDPM(B, device)

    model = UNet(
        T_steps, img_ch, img_size,
        down_chs=down_chs,
        t_embed_dim=8,
        c_embed_dim=n_classes,
    ).to(device)
    model = train.torch.prepare_model(model)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    train_ds = train.get_dataset_shard("train")

    augment = T.RandomCrop(img_size, padding=4)

    for epoch in range(epochs):
        model.train()
        total_loss, n_batches = 0.0, 0

        for ray_batch in train_ds.iter_torch_batches(
            batch_size=batch_size,
            dtypes={"image": torch.float32, "label": torch.int64},
            device=device,
            drop_last=True,
        ):
            x     = torch.stack([augment(xi) for xi in ray_batch["image"]])
            c_raw = ray_batch["label"]
            t     = torch.randint(0, T_steps, (x.shape[0],), device=device).float()

            c_hot, c_mask = get_context_mask(c_raw, c_drop_prob, n_classes, device)

            optimizer.zero_grad()
            loss = ddpm.get_loss(model, x, t, c_hot, c_mask)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches  += 1

        avg_loss = total_loss / max(n_batches, 1)

        if train.get_context().get_world_rank() == 0:
            print(f"[Epoch {epoch:03d}] loss={avg_loss:.5f}")

            if epoch % 10 == 0 or epoch == epochs - 1:
                model.eval()
                c_test       = torch.arange(n_classes, device=device)
                c_hot_t, _   = get_context_mask(c_test, 0.0, n_classes, device)
                x_gen        = sample_w(
                    model, ddpm,
                    (img_ch, img_size, img_size),
                    T_steps, c_hot_t, device, w=1.0,
                )
                grid = make_grid(x_gen.cpu(), nrow=n_classes)
                save_image(grid, os.path.join(save_dir, f"ep{epoch:03d}.png"))
                model.train()

        checkpoint = None
        if train.get_context().get_world_rank() == 0 and (
            epoch % 10 == 0 or epoch == epochs - 1
        ):
            import json

            ckpt_dir = os.path.join(save_dir, f"checkpoint_ep{epoch:03d}")
            os.makedirs(ckpt_dir, exist_ok=True)
            
            print(f"[train] Saving checkpoint to {ckpt_dir}")
            torch.save(model.state_dict(), os.path.join(ckpt_dir, "model.pt"))
            torch.save(optimizer.state_dict(), os.path.join(ckpt_dir, "optimizer.pt"))
            with open(os.path.join(ckpt_dir, "metadata.json"), "w") as f:
                json.dump({"epoch": epoch, "config": config}, f)
            print(f"[train] Checkpoint saved successfully")
            
            checkpoint = Checkpoint.from_directory(ckpt_dir)

        train.report({"loss": avg_loss, "epoch": epoch}, checkpoint=checkpoint)


# Entry point
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs",      type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    args = parser.parse_args()

    ray.init(address=os.environ.get("RAY_ADDRESS", None), ignore_reinit_error=True)

    cfg = FlowerConfig()
    if args.epochs:
        cfg.epochs = args.epochs
    if args.num_workers:
        cfg.num_workers = args.num_workers

    from functools import partial
    raw_ds = build_ray_dataset(cfg)
    ds     = raw_ds.map_batches(
        partial(preprocess_batch, img_size=cfg.img_size),
        batch_size=256,
        num_cpus=2,
    )

    loop_config = {
        "lr":          cfg.lr,
        "epochs":      cfg.epochs,
        "batch_size":  cfg.batch_size,
        "T_steps":     cfg.T_steps,
        "down_chs":    list(cfg.down_chs),
        "c_drop_prob": cfg.c_drop_prob,
        "img_size":    cfg.img_size,
        "img_ch":      cfg.img_ch,
        "n_classes":   cfg.n_classes,
        "save_dir":    cfg.save_dir,
    }

    trainer = TorchTrainer(
        train_loop_per_worker=train_loop_per_worker,
        train_loop_config=loop_config,
        scaling_config=ScalingConfig(
            num_workers=cfg.num_workers,
            use_gpu=cfg.use_gpu,
        ),
        datasets={"train": ds},
        run_config=RunConfig(
            storage_path="/workspace",
            name="flower_ddpm",
        ),
    )

    result = trainer.fit()

    print("\n" + "="*60)
    print("Training complete.")
    print(f"Final loss : {result.metrics['loss']:.5f}")
    print(f"Checkpoint : {result.checkpoint}")
    print("="*60)
    print("\nNext step:")
    print(f"  python serve.py --checkpoint \"{result.checkpoint.path}\"")


if __name__ == "__main__":
    main()
