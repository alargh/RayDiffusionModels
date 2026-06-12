import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")


class DDPM:
    def __init__(self, B, device):
        self.B = B
        self.T = len(B)
        self.device = device

        self.a = 1.0 - self.B
        self.a_bar = torch.cumprod(self.a, dim=0)
        self.sqrt_a_bar = torch.sqrt(self.a_bar)
        self.sqrt_one_minus_a_bar = torch.sqrt(1 - self.a_bar)
        self.sqrt_a_inv = torch.sqrt(1 / self.a)
        self.pred_noise_coeff = (1 - self.a) / torch.sqrt(1 - self.a_bar)

    def q(self, x_0, t):
        t = t.int()
        noise = torch.randn_like(x_0)
        sqrt_a_bar_t           = self.sqrt_a_bar[t, None, None, None]
        sqrt_one_minus_a_bar_t = self.sqrt_one_minus_a_bar[t, None, None, None]
        x_t = sqrt_a_bar_t * x_0 + sqrt_one_minus_a_bar_t * noise
        return x_t, noise

    def get_loss(self, model, x_0, t, *model_args):
        x_noisy, noise = self.q(x_0, t)
        noise_pred = model(x_noisy, t, *model_args)
        
        # Validate shapes (defensive check for tensor dimension mismatches)
        if noise_pred.shape != noise.shape:
            print(f"[WARNING] Shape mismatch: noise {noise.shape} vs noise_pred {noise_pred.shape}")
            if len(noise_pred.shape) == 3 and len(noise.shape) == 4:
                noise_pred = noise_pred.unsqueeze(1)
            elif noise_pred.numel() == noise.numel():
                noise_pred = noise_pred.reshape(noise.shape)
        
        return F.mse_loss(noise, noise_pred)

    @torch.no_grad()
    def reverse_q(self, x_t, t, e_t):
        """Reverse diffusion step: denoise x_t to x_{t-1}.
        
        Args:
            x_t: Noisy image tensor, shape (B, C, H, W)
            t: Time step indices, shape (B,)
            e_t: Predicted noise, shape (B, C, H, W)
        
        Returns:
            x_{t-1}: Denoised image, shape (B, C, H, W)
        """
        t = t.int()
        # Index coefficients and reshape to (B, 1, 1, 1) for proper broadcasting with (B, C, H, W)
        pred_noise_coeff_t = self.pred_noise_coeff[t].reshape(-1, 1, 1, 1)
        sqrt_a_inv_t       = self.sqrt_a_inv[t].reshape(-1, 1, 1, 1)
        u_t = sqrt_a_inv_t * (x_t - pred_noise_coeff_t * e_t)
        if t[0] == 0:
            return u_t
        else:
            B_t       = self.B[t - 1].reshape(-1, 1, 1, 1)
            new_noise = torch.randn_like(x_t)
            return u_t + torch.sqrt(B_t) * new_noise


def get_context_mask(c, drop_prob, num_classes, device):
    """Standalone — no global dependencies, safe inside Ray workers."""
    c_hot  = F.one_hot(c.to(torch.int64), num_classes=num_classes).float().to(device)
    c_mask = torch.bernoulli(
        torch.ones_like(c_hot).float() - drop_prob
    ).to(device)
    return c_hot, c_mask


@torch.no_grad()
def sample_w(model, ddpm, input_size, T, c_hot, device, w=1.0):
    """
    Classifier-Free Guidance sampling.
    w=0  → no guidance (pure model)
    w>0  → stronger class conditioning (w=1 is a good default)

    Returns generated images shape (n, C, H, W).
    """
    n         = c_hot.shape[0]
    x_t       = torch.randn(n, *input_size).to(device)

    # Double batch: conditioned + unconditioned
    c_double  = c_hot.repeat(2, 1)
    c_mask    = torch.ones_like(c_double).to(device)
    c_mask[n:] = 0.0   # second half is unconditional

    for i in range(T - 1, -1, -1):
        t          = torch.full((n,), i, device=device).float()
        x_t_double = x_t.repeat(2, 1, 1, 1)
        t_double   = t.repeat(2)

        e_t        = model(x_t_double, t_double, c_double, c_mask)
        e_cond     = e_t[:n]
        e_uncond   = e_t[n:]
        e_guided   = (1 + w) * e_cond - w * e_uncond

        x_t = ddpm.reverse_q(x_t, t, e_guided)

    return x_t
