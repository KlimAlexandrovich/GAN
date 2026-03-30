import torch
from tensordict import TensorDict
from abc import ABC, abstractmethod
from enum import Enum, auto


# %% md
## Training States
# **Enum to distinguish between Generator and Discriminator training steps.**

class TrainState(Enum):
    """ Enum representing the current training state (Generator or Discriminator). """
    GEN = auto()
    DIS = auto()


# %% md
## Base Classes and Typing
# **Abstract base classes to define the interface for loss functions and model modules.**
class LossFunction(ABC):
    """ Abstract base class for GAN loss functions. """

    @abstractmethod
    def __call__(self, td: TensorDict, state: TrainState) -> torch.Tensor:
        """
        Computes the loss value.

        Args:
            td: TensorDict containing results from the pipeline forward pass.
            state: The current training state (GEN or DIS).
        """


class GeneratorModule(ABC):
    """ Interface for Generator modules. """

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Latent noise vector of shape (batch_size, hidden_size).
        Returns:
            Generated images of shape (batch_size, channels, height, width).
        """


class DiscriminatorModule(ABC):
    """ Interface for Discriminator modules. """

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Images of shape (batch_size, channels, height, width).
        Returns:
            Validity scores of shape (batch_size, 1).
        """
