import torch
from torch import nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torch.nn.utils import get_total_norm, clip_grad_norm_
from tensordict import TensorDict
from tensordict.nn import TensorDictModule
from dataclasses import dataclass
from collections import defaultdict
from tqdm import tqdm
from typing import Callable, Optional, Self, Generator
# Custom modules.
from base_types import TrainState, LossFunction
from configs import Configurations
from Logger import Logger
from utils import except_keyboard_interrupt, mean_dict


# %% md
### Optimization and Training Utilities

@dataclass
class Optimizer:
    """
    A wrapper for PyTorch optimizer, scheduler, and loss function.

    Args:
        get_params: A callable that returns model parameters.
        get_state: A callable that returns model state_dict.
        loss_fn: The loss function to use.
        options: Training configurations.
    """
    get_params: Callable[[], Generator[nn.parameter.Parameter]]
    get_state: Callable[[], dict[str, nn.parameter.Parameter]]
    loss_fn: Optional[LossFunction]
    options: Configurations
    # Post initialization.
    optimizer: Optional[torch.optim.Optimizer] = None
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None
    __epoch: int = 0

    def __post_init__(self):
        """ Initializes the Adam optimizer and Cosine Annealing scheduler. """
        if self.optimizer is None: self.optimizer = torch.optim.Adam(
            self.get_params(), lr=self.options.lr, betas=(0.5, 0.999)
        )
        if self.scheduler is None: self.scheduler = CosineAnnealingLR(
            self.optimizer, T_max=self.options.n_epochs, eta_min=self.options.min_lr
        )

    def zero_grad(self) -> None:
        """ Resets gradients. """
        self.optimizer.zero_grad()

    def get_grad_norm(self) -> float:
        """ Returns the total L2 norm of gradients. """
        return get_total_norm(self.get_params()).item()

    def step(self, epoch: int) -> None:
        """ Performs an optimization step with gradient clipping. """
        clip_grad_norm_(self.get_params(), self.options.clipping)
        self.optimizer.step()
        if self.__epoch != epoch:
            # Make a scheduler step once at an epoch.
            self.__epoch = epoch
            self.scheduler.step()


class GANTrainer:
    """
    Main class to handle the GAN training loop, validation, and logging.

    Args:
        gen: Generator training pipeline.
        dis: Discriminator training pipeline.
        gen_opt: Optimizer for the Generator.
        dis_opt: Optimizer for the Discriminator.
        manager: Logger instance.
    """

    def __init__(self,
                 gen: TensorDictModule,
                 dis: TensorDictModule,
                 gen_opt: Optimizer,
                 dis_opt: Optimizer,
                 manager: Logger):
        self.gen = gen
        self.dis = dis
        self.gen_opt = gen_opt
        self.dis_opt = dis_opt
        self.manager = manager
        self.__epoch: int = 0

    def perform_hooks(self, error: dict[str, float]) -> None:
        """ Logs metrics and saves checkpoints. """
        if self.__epoch % self.manager.options.metrics_save_freq == 0:
            special_metrics: dict[str, int | float] = dict(
                d_grad_norm=self.dis_opt.get_grad_norm(),
                g_grad_norm=self.gen_opt.get_grad_norm(),
            )
            scalars: dict[str, int | float] = error | special_metrics
            self.manager.set_scalars(**scalars)
        if self.__epoch % self.manager.options.weights_save_freq == 0:
            # TODO: Model names should be initialized automatically. This may break compatibility with Logger.
            self.manager.checkpoint(weights=self.gen_opt.get_state(), model="generator")
            self.manager.checkpoint(weights=self.dis_opt.get_state(), model="discriminator")

    @staticmethod
    def evaluate(module: TensorDictModule, optimizer: Optimizer, batch: TensorDict, state: TrainState) -> torch.Tensor:
        """ Performs a forward pass and computes loss. """
        output: TensorDict = module(batch)
        loss: torch.Tensor = optimizer.loss_fn(output, state)
        return loss

    def forward(self, module: TensorDictModule, optimizer: Optimizer, batch: TensorDict, state: TrainState) -> float:
        """ Performs a full training step (forward, backward, optimize). """
        loss: torch.Tensor = self.evaluate(module, optimizer, batch, state)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step(self.__epoch)
        return loss.item()

    def train_step(self, batch: TensorDict) -> tuple[float, float]:
        """ Performs training steps for both Discriminator and Generator. """
        self.dis.train(True), self.gen.train(True)
        d_loss: float = self.forward(self.dis, self.dis_opt, batch.copy(), TrainState.DIS)
        g_loss: float = self.forward(self.gen, self.gen_opt, batch.copy(), TrainState.GEN)
        return d_loss, g_loss

    def valid_step(self, batch: TensorDict) -> tuple[float, float]:
        """ Performs validation steps for both Discriminator and Generator. """
        self.dis.train(False), self.gen.train(False)
        d_loss: float = self.evaluate(self.dis, self.dis_opt, batch.copy(), TrainState.DIS).item()
        g_loss: float = self.evaluate(self.gen, self.gen_opt, batch.copy(), TrainState.GEN).item()
        return d_loss, g_loss

    @except_keyboard_interrupt
    def start_loop(
            self,
            n_epochs: int,
            train_data: DataLoader[TensorDict],
            valid_data: DataLoader[TensorDict],
            special_fn: Optional[Callable[[], None]] = None
    ) -> Self:
        """ Executes the full training loop over multiple epochs. """
        progress_bar = tqdm(range(n_epochs), total=n_epochs)
        for epoch in progress_bar:
            self.__epoch = epoch
            error: defaultdict[str, list[float]] = defaultdict(list)
            # Training.
            for idx, batch in enumerate(train_data):
                d_loss, g_loss = self.train_step(batch)
                error["train_d_loss"].append(d_loss), error["train_g_loss"].append(g_loss)
            # Validation.
            for idx, batch in enumerate(valid_data):
                d_loss, g_loss = self.valid_step(batch)
                error["valid_d_loss"].append(d_loss), error["valid_g_loss"].append(g_loss)
            # Averaging loss values for each key in the dictionary.
            mean_error: dict[str, float] = mean_dict(error)
            progress_bar.desc = "; ".join([f"{key}: {value:.5f}" for key, value in mean_error.items()])
            self.perform_hooks(mean_error)
            special_fn() if (special_fn is not None) else None
        return self
