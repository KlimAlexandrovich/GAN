import os
import torch
import random
from tensordict import TensorDict
from dataclasses import dataclass
from kagglehub import dataset_download
from typing import Optional, Callable, Any, Self
from tqdm import tqdm


# %% md
## Dataset Management and Configuration

class TensorDictDataset(TensorDict):
    """ A custom dataset class extending TensorDict for handling images and targets. """

    def __init__(self, images: torch.Tensor, target: torch.Tensor, batch_size: Any = None, device: Any = None):
        """ Initialize TensorDictDataset with images and target labels. """
        super().__init__(images=images, target=target, batch_size=batch_size, device=device)

    def sample(self, size: int, device: torch.device = torch.device("cpu")) -> Self:
        """ Randomly sample a subset of the dataset. """
        indexes: list[int] = random.sample(range(len(self)), size)
        return self[indexes].unlock_().to(device)


@dataclass
class KaggleDataConfig:
    """
    Configuration for downloading and listing Kaggle datasets.

    Attributes:
        kaggle_name: Name of the dataset on Kaggle. Default: "samithsachidanandan/human-face-emotions"
        dataset_path: Local path where the dataset will be stored. Default: "datasets/kagglehub/human-face-emotions"
        memmap_path: Directory for storing memory-mapped tensors. Default: "memmap"
        logs_path: Directory for storing training logs. Default: "logs"
    """
    kaggle_name: str = "samithsachidanandan/human-face-emotions"
    dataset_path: str = "/Users/klimdajneko/datasets/kagglehub/human-face-emotions"
    memmap_path: str = "memmap"
    logs_path: str = "logs"

    def download(self):
        """ Downloads the dataset from Kaggle using kagglehub. """
        os.environ["KAGGLEHUB_CACHE"] = self.dataset_path
        cache_path: str = dataset_download(handle=self.kaggle_name)
        print(f"Dataset downloaded successful at {cache_path}")
        return self

    def as_list(self, validation: Optional[Callable[[str], bool]] = None) -> list[str]:
        """
        Returns a list of file paths from the dataset directory.

        Args:
            validation: A function to filter files (e.g., check for image extensions).
        """
        validation: Callable[[str], bool] = (lambda x: True) if (validation is None) else validation
        storage: list[str] = []
        for folder, _, files in os.walk(self.dataset_path):
            for file in files:
                full_path = os.path.join(folder, file)
                storage.append(full_path) if validation(full_path) else None
        return storage


def build_dataset(
        data: list[str],
        img_transform: Callable[[str], torch.Tensor],
        trg_transform: Callable[[str], torch.Tensor],
        img_shape: tuple[int, ...],
        memmap: Optional[str] = None,
) -> TensorDictDataset:
    """
    Creates a TensorDictDataset from a list of image paths.

    Args:
        data: List of paths to image files.
        img_transform: Transformation to apply to images.
        trg_transform: Transformation to apply to labels.
        img_shape: Expected shape of a single image (C, H, W).
        memmap: Path to save memory-mapped tensors (optional).
    """
    tensordict = TensorDictDataset(
        images=torch.zeros((len(data), *img_shape), dtype=torch.float32),
        target=torch.zeros((len(data),), dtype=torch.long),
        batch_size=len(data),
    )
    tensordict = tensordict.memmap(memmap) if isinstance(memmap, str) else tensordict
    progress_bar = tqdm(enumerate(data), total=len(data))
    for idx, info in progress_bar:
        tensordict["images"][idx], tensordict["target"][idx] = img_transform(info), trg_transform(info)
    return tensordict
