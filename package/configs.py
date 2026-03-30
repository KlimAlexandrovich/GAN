import torch
from dataclasses import dataclass


@dataclass
class Configurations:
    """
    General training configurations.

    Attributes:
        hidden_size: Dimension of the latent vector (Z). Default: 100.
        batch_size: Number of samples per training step. Default: 128.
        lr: Initial learning rate. Default: 2e-4.
        min_lr: Minimum learning rate for scheduler.Default: 1e-6.
        clipping: Gradient clipping value. Default: 10.
        n_epochs: Total number of training epochs. Default: 200.
        dev: Computing device (e.g., 'cuda', 'mps', 'cpu'). Default: "mps".
        cpu: CPU device (e.g., 'cuda', 'mps', 'cpu'). Default: "cpu".
    """
    # Model parameters.
    hidden_size: int = 100
    batch_size: int = 128
    # Train parameters.
    lr: float = 2e-4
    min_lr: float = 1e-6
    clipping: float = 10
    n_epochs: int = 200
    # Devices.
    dev: torch.device = torch.device("mps")
    cpu: torch.device = torch.device("cpu")


@dataclass
class LogsConfig:
    """
    Configuration for logging metrics and saving checkpoints.

    Attributes:
        log_dir: Root directory for logs. Default: "logs".
        metrics_save_freq: Frequency of saving scalar metrics (in epochs). Default: 1.
        weights_save_freq: Frequency of saving model checkpoints (in epochs). Default: 20.
    """
    log_dir: str = "logs"
    metrics_save_freq: int = 1
    weights_save_freq: int = 20
