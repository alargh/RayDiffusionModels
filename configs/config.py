from dataclasses import dataclass, field
from typing import List, Tuple
import torch


@dataclass
class FlowerConfig:
    # Data
    # data_dir:    str       = "data/cropped_flowers/"
    data_dir:    str       = "flower_photos/"
    data_labels: List[str] = field(default_factory=lambda: ["daisy", "sunflowers", "roses"])
    img_size:    int       = 32
    img_ch:      int       = 3

    # Diffusion
    T_steps:  int   = 400
    B_start:  float = 0.0001
    B_end:    float = 0.02

    # Model
    down_chs:    Tuple[int, ...] = (256, 256, 512)
    t_embed_dim: int             = 8

    # Training
    lr:          float = 1e-4
    epochs:      int   = 100
    batch_size:  int   = 16
    c_drop_prob: float = 0.1
    save_dir:    str   = "04_images/"

    # Ray
    num_workers: int  = 2
    use_gpu:     bool = torch.cuda.is_available()

    @property
    def n_classes(self) -> int:
        return len(self.data_labels)

    @property
    def input_size(self) -> Tuple[int, int, int]:
        return (self.img_ch, self.img_size, self.img_size)
