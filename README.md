# RayDiffusionModels

**Distributed diffusion model training and inference using Ray and PyTorch**

## About

RayDiffusionModels implements Denoising Diffusion Probabilistic Models (DDPM) with a distributed training pipeline powered by Ray. The system includes model training, HTTP-based inference serving, and batch generation capabilities for synthetic image creation.

The model learns to generate images by reversing the diffusion process—gradually denoising random noise into coherent images through learned score functions.

## Key Features

- **Distributed Training** — Multi-worker training with Ray.train and TorchTrainer
- **Scalable Data Loading** — Ray.data for distributed image preprocessing across CPUs
- **HTTP Inference Service** — Ray.serve deployment for on-demand generation
- **UNet Architecture** — Modern diffusion backbone with multi-scale feature processing
- **Batch Generation** — Efficient sampling and image synthesis pipelines

## Architecture

### Ray Integration

| Module | Purpose |
|--------|---------|
| **ray.data** | Distributed image loading and validation across multiple workers |
| **ray.train** | Multi-worker distributed training with TorchTrainer and GPU scaling |
| **ray.serve** | HTTP endpoint deployment for inference and generation |

### Core Components

- **UNet** — Noise prediction network with timestep and context conditioning
- **DDPM** — Diffusion model implementing forward and reverse processes
- **configs/** — Hyperparameter and model configuration management
- **utils/** — Training utilities, sampling algorithms, and model operations

## Project Structure

```
RayDiffusionModels/
├── train.py          # Distributed training with Ray.train
├── serve.py          # Ray.serve HTTP inference service
├── generate.py       # Batch image generation
├── configs/          # Configuration and hyperparameters
├── utils/            # DDPM, UNet, and utility functions
└── docker-compose.yml # Container orchestration
```