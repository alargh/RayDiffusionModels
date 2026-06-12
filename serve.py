"""
ray.serve — deploy the trained DDPM as an HTTP inference service
"""

import argparse
import io
import os

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.utils import make_grid
import torchvision.transforms.functional as TF

import ray
from ray import serve
from starlette.requests import Request
from starlette.responses import Response

from configs.config import FlowerConfig
from utils.ddpm_utils import DDPM, get_context_mask, sample_w
from utils.UNet_utils import UNet


def load_model(checkpoint_path: str, cfg: FlowerConfig, device):
    """Load UNet weights from a checkpoint directory."""
    import os
    
    model_path = os.path.join(checkpoint_path, "model.pt")
    model_state = torch.load(model_path, map_location=device)

    model = UNet(
        cfg.T_steps, cfg.img_ch, cfg.img_size,
        down_chs=cfg.down_chs,
        t_embed_dim=cfg.t_embed_dim,
        c_embed_dim=cfg.n_classes,
    ).to(device)

    state = {k.replace("module.", ""): v for k, v in model_state.items()}
    model.load_state_dict(state)
    model.eval()
    print(f"[serve] Model loaded from {checkpoint_path}")
    return model


def tensor_to_png_bytes(tensor: torch.Tensor) -> bytes:
    """Convert a (C,H,W) tensor in [-1,1] to PNG bytes."""
    tensor = (tensor + 1) / 2          # → [0, 1]
    tensor = tensor.clamp(0, 1)
    pil    = TF.to_pil_image(tensor.cpu())
    buf    = io.BytesIO()
    pil.save(buf, format="PNG")
    return buf.getvalue()


# Ray Serve deployment
@serve.deployment(
    num_replicas=1,
    ray_actor_options={"num_gpus": 1 if torch.cuda.is_available() else 0},
)
class FlowerGenerator:
    """
    Ray Serve deployment class.
    Ray instantiates this as an actor and routes HTTP requests to __call__.
    Multiple replicas can be spawned for parallel inference.
    """

    def __init__(self, checkpoint_path: str):
        self.cfg    = FlowerConfig()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        B            = torch.linspace(
            self.cfg.B_start, self.cfg.B_end, self.cfg.T_steps
        ).to(self.device)
        self.ddpm    = DDPM(B, self.device)
        self.model   = load_model(checkpoint_path, self.cfg, self.device)

        print(f"[serve] FlowerGenerator ready on {self.device}")
        print(f"[serve] Known classes: {self.cfg.data_labels}")

    async def __call__(self, request: Request) -> Response:
        """
        POST /generate
        Body (JSON): {"class": "roses", "n": 4, "w": 1.0}

        Returns: PNG image (grid of n generated flowers)
        """
        body      = await request.json()
        class_name = body.get("class", "roses")
        n          = int(body.get("n", 4))
        w          = float(body.get("w", 1.0))

        if class_name not in self.cfg.data_labels:
            return Response(
                content=f"Unknown class '{class_name}'. "
                        f"Choose from: {self.cfg.data_labels}",
                status_code=400,
            )

        class_idx = self.cfg.data_labels.index(class_name)
        c         = torch.full((n,), class_idx, device=self.device)
        c_hot, _  = get_context_mask(c, 0.0, self.cfg.n_classes, self.device)

        print(f"[serve] Generating {n}x '{class_name}' (w={w})")
        x_gen = sample_w(
            self.model, self.ddpm,
            self.cfg.input_size,
            self.cfg.T_steps,
            c_hot, self.device, w=w,
        )

        # Return a grid image as PNG
        grid      = make_grid(x_gen.cpu(), nrow=n)
        png_bytes = tensor_to_png_bytes(grid)

        return Response(content=png_bytes, media_type="image/png")


# Entry point
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint", type=str, required=True,
        help="Path to Ray Train checkpoint directory (printed by train.py)"
    )
    parser.add_argument(
        "--port", type=int, default=8000,
        help="HTTP port for the serve endpoint (default: 8000)"
    )
    args = parser.parse_args()

    ray.init(address=os.environ.get("RAY_ADDRESS", None), ignore_reinit_error=True)

    serve.run(FlowerGenerator.bind(checkpoint_path=args.checkpoint), name="generate", route_prefix="/generate", host="0.0.0.0", port=args.port)

    print("\n" + "="*60)
    print(f"Ray Serve is running at http://localhost:{args.port}/generate")
    print("="*60)

if __name__ == "__main__":
    main()
