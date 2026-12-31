import os
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import v2
from PIL import Image

class SignalDataset(Dataset):
    def __init__(self, csv_file: str, img_dir: str, is_test: bool = False, normalize: bool = True, mean: list = None, std: list = None):
        self.data_frame = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.is_test = is_test
        # convert image to pytorch tensor and scale pixels to [0, 1]
        self.transform = transforms.ToTensor()
        # earliest models didnt do this but i cant keep all legacy code too much
        self.normalize = normalize

        self.mean = mean if mean is not None else [0.2658759355545044, 0.04985193908214569, 0.3591168224811554]
        self.std = std if std is not None else [0.029122211039066315, 0.1173831969499588, 0.05735074728727341]

    def __len__(self): # size of the dataset
        return len(self.data_frame)

    # obviously this was for rgb only
    def fetch_dataset_meanstd(self):
        sum_channels = torch.zeros(3)
        sum_sq_channels = torch.zeros(3)
        pixel_count = 0
        # force norm off to read raw pixel dist
        original_norm_state = self.normalize
        self.normalize = False

        # this runs for every fold individually obviously else data leakage not good
        for idx in range(len(self)):
            img_tensor, _ = self[idx] if not self.is_test else (self[idx][0], None)

            sum_channels += img_tensor.sum(dim=(1, 2))
            sum_sq_channels += (img_tensor ** 2).sum(dim=(1, 2))
            pixel_count += img_tensor.size(1) * img_tensor.size(2)

        self.normalize = original_norm_state
        mean = sum_channels / pixel_count
        var = sum_sq_channels / pixel_count - mean ** 2
        std = torch.sqrt(var)

        return mean.tolist(), std.tolist()

    def __getitem__(self, idx):
        img_name = str(self.data_frame.iloc[idx, 0])
        img_path = os.path.join(self.img_dir, img_name)

        # remove alpha channel
        image = Image.open(img_path).convert('RGB')
        image = self.transform(image)

        # normalize pixels with precomputed mean and std
        if self.normalize:
            normalizer = v2.Normalize(mean=self.mean, std=self.std)
            image = normalizer(image)

        if not self.is_test:
            # extract label and shift to 0-index for secret reasons
            label = int(self.data_frame.iloc[idx, 1]) - 1
            return image, label
        else:
            # for test set return image and filename for submission file
            return image, img_name

class SignalDatasetRem(Dataset):
    def __init__(self, csv_file: str, img_dir: str, is_test: bool = False, normalize: bool = True, mean: list = None, std: list = None):
        self.data_frame = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.is_test = is_test
        # convert image to pytorch tensor and scale pixels to [0, 1]
        self.transform = transforms.ToTensor()
        self.normalize = normalize

        self.mean = mean if mean is not None else [0.2658759355545044, 0.04985193908214569, 0.3591168224811554]
        self.std = std if std is not None else [0.029122211039066315, 0.1173831969499588, 0.05735074728727341]

    # just to be here
    def __len__(self): # size of the dataset
        return len(self.data_frame)

    def fetch_dataset_meanstd(self, num_channels):
        sum_channels = torch.zeros(num_channels)
        sum_sq_channels = torch.zeros(num_channels)
        pixel_count = 0
        # force norm off to read raw pixel dist
        original_norm_state = self.normalize
        self.normalize = False

        # this time we also have a customizable number of channels good
        for idx in range(len(self)):
            img_tensor, _ = self[idx] if not self.is_test else (self[idx][0], None)

            sum_channels += img_tensor.sum(dim=(1, 2))
            sum_sq_channels += (img_tensor ** 2).sum(dim=(1, 2))
            pixel_count += img_tensor.size(1) * img_tensor.size(2)

        self.normalize = original_norm_state
        mean = sum_channels / pixel_count
        var = sum_sq_channels / pixel_count - mean ** 2
        std = torch.sqrt(var)

        return mean.tolist(), std.tolist()

    # normalization happens on the fly
    def __getitem__(self, idx):
        img_name = str(self.data_frame.iloc[idx, 0])
        img_path = os.path.join(self.img_dir, img_name)

        # remove alpha channel and convert to RGB or grayscale
        image = Image.open(img_path).convert('RGB')
        image = self.transform(image)

        # normalize pixels with precomputed mean and std
        if self.normalize:
            normalizer = v2.Normalize(mean=self.mean, std=self.std)
            image = normalizer(image)

        if not self.is_test:
            target_vector = self.data_frame.iloc[idx, 1:6].values.astype('float32')
            return image, torch.tensor(target_vector, dtype=torch.float32)
        else:
            return image, img_name
