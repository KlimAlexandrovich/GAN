import numpy as np
import torch
from tensordict import TensorDict
from torchvision.utils import make_grid
import matplotlib.pyplot as plt


def is_image(path: str) -> bool:
    """ Checks if the file path points to an image. """
    return path.endswith((".png", ".jpg", ".jpeg"))


def show_data(data: TensorDict, *keys: str) -> None:
    """ Display a grid of images from the given TensorDict for specified keys. """
    assert len(data) <= 10, "Compatibility error, only sample lt 10."
    grids: list[torch.Tensor] = []
    for key in keys:
        grid = make_grid(data[key], nrow=10, padding=10, normalize=True).cpu().permute(1, 2, 0).numpy()
        grids.append(grid)
    union = np.concatenate(grids, axis=0)
    plt.imshow(union)
    plt.grid(False)
    plt.show()


def mean_dict[Type](arg: dict[Type, list[int | float]]) -> dict[Type, float]:
    """ Computes the mean value for each key in a dictionary of lists. """
    return {key: (sum(sequence) / len(sequence) if len(sequence) > 0 else 0) for key, sequence in arg.items()}


def except_keyboard_interrupt(func):
    """ Decorator to catch `KeyboardInterrupt` and exit gracefully. """

    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except KeyboardInterrupt:
            print("Process interrupted by user.")

    return wrapper
