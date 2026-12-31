import torch
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from torchvision.utils import save_image
from torchvision.transforms import v2
from signal_dataset import SignalDataset, SignalDatasetRem
from utils import read_r, read_r_rem

"""
initial data augmenter; generates csv files with integer type label (class number), implements:
    - gaussian noise
    - random erasing
    - mixup
    - color jittering
"""
class SignalDatasetAugmentation:
    def __init__(self, loader: SignalDataset, iteration: int = 1):
        self.loader = loader
        self.aug_type = ""
        self.iteration = iteration

        # mapping for new csv file
        self.new_metadata = []

    def _save_aug_image(self, aug_tensor, og_name, og_label):
        # generate random image name (similar to given dataset)
        new_filename = f'{og_name}_{self.aug_type}.png'
        new_filepath = os.path.join(f'train_{self.aug_type}_{str(self.iteration)}/', new_filename)
        save_image(aug_tensor, read_r(new_filepath))
        self.new_metadata.append({'id': new_filename, 'label': og_label})

    def _fetch_from_csv(self, num_of_samples: int = 1500):
        # sample num_of_samples photos from each class
        samples = self.loader.data_frame.groupby('label').sample(n=num_of_samples, random_state=42)
        return samples

    def apply_gaussian_noise(self, sigma, mean: float = 0.0):
        self.new_metadata = []
        self.aug_type = "gn"
        os.makedirs(read_r(f'train_{self.aug_type}_{str(self.iteration)}'), exist_ok=True)
        gn_injection = v2.GaussianNoise(mean=mean, sigma=sigma)

        for i in range(len(self.loader)):
            image_tensor, og_label = self.loader[i]
            og_name = str(self.loader.data_frame.iloc[i, 0]).split('.')[0]

            og_label += 1 # shift back to 1-indexed for csv
            noisy_img = gn_injection(image_tensor)

            self._save_aug_image(noisy_img, og_name, og_label)

        df = pd.DataFrame(self.new_metadata)
        df.to_csv(read_r(f'train_{self.aug_type}_{str(self.iteration)}.csv'), index=False, columns=['id', 'label'])
        print(f"augmentation complete and saved to 'data/train_{self.aug_type}_{str(self.iteration)}.csv'")


    def apply_random_erasing(self, scale, ratios, p: float = 0.8):
        self.new_metadata = []
        self.aug_type = "re"
        os.makedirs(read_r(f'train_{self.aug_type}_{str(self.iteration)}'), exist_ok=True)

        re_injection_hor = v2.RandomErasing(p=p, scale=scale, ratio=ratios[0])
        re_injection_ver = v2.RandomErasing(p=p, scale=scale, ratio=ratios[1])
        batches = self._fetch_from_csv()

        for i in batches.index:
            image_tensor, og_label = self.loader[i]
            og_name = str(self.loader.data_frame.iloc[i, 0]).split('.')[0]

            og_label += 1 # shift back to 1-indexed for csv
            erased_img = re_injection_hor(image_tensor)
            erased_img = re_injection_ver(erased_img)

            self._save_aug_image(erased_img, og_name, og_label)

        df = pd.DataFrame(self.new_metadata)
        df.to_csv(read_r(f'train_{self.aug_type}_{str(self.iteration)}.csv'), index=False, columns=['id', 'label'])
        print(f"augmentation complete and saved to 'data/train_{self.aug_type}_{str(self.iteration)}.csv'")

    def apply_mixup(self, alpha: float = 0.4):
        self.new_metadata = []
        self.aug_type = "mu"
        os.makedirs(read_r(f'train_{self.aug_type}_{str(self.iteration)}'), exist_ok=True)

        for i in range(len(self.loader)):
            # fetch base image
            img1, label1 = self.loader[i]
            og_name = str(self.loader.data_frame.iloc[i, 0]).split('.')[0]

            # fetch random second image from dataset
            rand_idx = torch.randint(0, len(self.loader), (1,)).item()
            img2, label2 = self.loader[rand_idx]

            # generate blending coefficient from beta distribution
            lam = np.random.beta(alpha, alpha)

            # blend the image tensors
            mixed_img = lam * img1 + (1 - lam) * img2

            # assign dominant label to maintain integer-csv compatibility
            dominant_label = label1 if lam > 0.5 else label2
            dominant_label += 1 # shift back to 1-indexed for csv

            self._save_aug_image(mixed_img, og_name, dominant_label)

        df = pd.DataFrame(self.new_metadata)
        df.to_csv(read_r(f'train_{self.aug_type}_{str(self.iteration)}.csv'), index=False, columns=['id', 'label'])
        print(f"augmentation complete and saved to 'data/train_{self.aug_type}_{str(self.iteration)}.csv'")

    def apply_color_jitter(self, brightness: float = 0.1, contrast: float = 0.1):
        self.new_metadata = []
        self.aug_type = "cj"
        os.makedirs(read_r(f'train_{self.aug_type}_{str(self.iteration)}'), exist_ok=True)

        cj_injection = v2.ColorJitter(brightness=brightness, contrast=contrast)
        batches = self._fetch_from_csv()

        for i in batches.index:
            image_tensor, og_label = self.loader[i]
            og_name = str(self.loader.data_frame.iloc[i, 0]).split('.')[0]

            og_label += 1 # shift back to 1-indexed for csv
            jittered_img = cj_injection(image_tensor)

            self._save_aug_image(jittered_img, og_name, og_label)

        df = pd.DataFrame(self.new_metadata)
        df.to_csv(read_r(f'train_{self.aug_type}_{str(self.iteration)}.csv'), index=False, columns=['id', 'label'])
        print(f"augmentation complete and saved to 'data/train_{self.aug_type}_{str(self.iteration)}.csv'")


"""
remastered data augmenter; generates csv files with label as one-hot vector of size 5 (class number), implements:
    - gaussian noise
    - random erasing
    - mixup
as mentioned, color jittering nuh good
"""
class SignalDatasetAugRem:
    def __init__(self, loader: SignalDatasetRem, num_classes: int = 5):
        self.loader = loader
        self.num_classes = num_classes

        # mapping for new csv file
        self.new_metadata = []
        self.aug_type = ""

    def _to_one_hot(self, label_idx: int):
        vec = np.zeros(self.num_classes, dtype=np.float32)
        vec[label_idx] = 1.0
        return vec

    def _save_aug_image(self, aug_tensor, og_name, label_vector):
        # generate random image name (similar to given dataset)
        new_filename = f'{og_name}_{self.aug_type}.png'
        new_filepath = os.path.join(f'train_{self.aug_type}/', new_filename)
        save_image(aug_tensor, read_r_rem(new_filepath))

        meta_row= {'id': new_filename}
        for c in range(self.num_classes):
            meta_row[f'label_{c}'] = float(label_vector[c])
        self.new_metadata.append(meta_row)

    def apply_gaussian_noise(self, sigma, mean: float = 0.0):
        self.new_metadata = []
        self.aug_type = "gn"
        os.makedirs(read_r_rem(f'train_{self.aug_type}'), exist_ok=True)
        gn_injection = v2.GaussianNoise(mean=mean, sigma=sigma)

        for i in range(len(self.loader)):
            image_tensor, og_label_idx = self.loader[i]
            og_name = str(self.loader.data_frame.iloc[i, 0]).split('.')[0]

            label_vector = self._to_one_hot(og_label_idx)
            noisy_img = gn_injection(image_tensor)

            self._save_aug_image(noisy_img, og_name, label_vector)

        df = pd.DataFrame(self.new_metadata)
        column_order = ['id'] + [f'label_{c}' for c in range(self.num_classes)]
        df.to_csv(read_r_rem(f'train_{self.aug_type}.csv'), index=False, columns=column_order)
        print(f"augmentation complete and saved to 'data_rem/train_{self.aug_type}.csv'")

    def apply_random_erasing(self, scale, ratios, p: float = 0.8):
        self.new_metadata = []
        self.aug_type = "re"
        os.makedirs(read_r_rem(f'train_{self.aug_type}'), exist_ok=True)

        re_injection_hor = v2.RandomErasing(p=p, scale=scale, ratio=ratios[0])
        re_injection_ver = v2.RandomErasing(p=p, scale=scale, ratio=ratios[1])

        for i in range(len(self.loader)):
            image_tensor, og_label_idx = self.loader[i]
            og_name = str(self.loader.data_frame.iloc[i, 0]).split('.')[0]

            label_vector = self._to_one_hot(og_label_idx)
            erased_img = re_injection_hor(image_tensor)
            erased_img = re_injection_ver(erased_img)

            self._save_aug_image(erased_img, og_name, label_vector)

        df = pd.DataFrame(self.new_metadata)
        column_order = ['id'] + [f'label_{c}' for c in range(self.num_classes)]
        df.to_csv(read_r_rem(f'train_{self.aug_type}.csv'), index=False, columns=column_order)
        print(f"augmentation complete and saved to 'data_rem/train_{self.aug_type}.csv'")

    def apply_mixup(self, alpha: float = 0.23):
        self.new_metadata = []
        self.aug_type = "mu"
        os.makedirs(read_r_rem(f'train_{self.aug_type}'), exist_ok=True)

        for i in range(len(self.loader)):
            # fetch primary target properties
            img1, label1_idx = self.loader[i]
            og_name = str(self.loader.data_frame.iloc[i, 0]).split('.')[0]

            # fetch random second element from dataset track list
            rand_idx = torch.randint(0, len(self.loader), (1,)).item()
            img2, label2_idx = self.loader[rand_idx]

            # convert base indices to soft distribution references
            vec1 = self._to_one_hot(label1_idx)
            vec2 = self._to_one_hot(label2_idx)

            # draw sample factor lambda from beta config dist
            lam = np.random.beta(alpha, alpha)

            # math cross-blend image pixel dist
            mixed_img = lam * img1 + (1.0 - lam) * img2

            mixed_label_vector = lam * vec1 + (1.0 - lam) * vec2

            self._save_aug_image(mixed_img, og_name, mixed_label_vector)

        df = pd.DataFrame(self.new_metadata)
        column_order = ['id'] + [f'label_{c}' for c in range(self.num_classes)]
        df.to_csv(read_r_rem(f'train_{self.aug_type}.csv'), index=False, columns=column_order)
        print(f"augmentation complete and saved to 'data_rem/train_{self.aug_type}.csv'")

def create_rem_dataset():
    loader = SignalDatasetRem(csv_file=read_r_rem('train.csv'), img_dir=read_r_rem('train'), normalize=False)
    # orchestrator for di entire dataset now
    base_rows = []
    for idx in range(len(loader.data_frame)):
        img_name = loader.data_frame.iloc[idx, 0]
        lbl_idx = int(loader.data_frame.iloc[idx, 1]) - 1

        row_dict = {'id': img_name}
        for c in range(5):
            row_dict[f'label_{c}'] = 1.0 if c == lbl_idx else 0.0
        base_rows.append(row_dict)

    df_base_mapped = pd.DataFrame(base_rows)
    df_base_mapped.to_csv(read_r_rem('train_soft.csv'), index=False)

    augrem = SignalDatasetAugRem(loader=loader, num_classes=5)
    augrem.apply_gaussian_noise(sigma=0.1)
    augrem.apply_random_erasing(scale=(0.005, 0.04), ratios=((4.0, 12.0), (0.08, 0.25)))
    augrem.apply_mixup(alpha=0.23)

# after di dataset done generated create 5 folds to be run fo the OOF (out of fold) executioner
def kfold_gen(num_folds: int = 5):
    main_train_csv = pd.read_csv(read_r_rem('train_soft.csv'))
    offline_gn = pd.read_csv(read_r_rem('train_gn.csv'))
    offline_re = pd.read_csv(read_r_rem('train_re.csv'))
    offline_mu = pd.read_csv(read_r_rem('train_mu.csv'))

    strat_labels = main_train_csv[[f'label_{c}' for c in range(5)]].values.argmax(axis=1)
    skf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=42)
    os.makedirs(read_r_rem('folds'), exist_ok=True)

    for fold, (train_index, val_index) in enumerate(skf.split(main_train_csv, strat_labels)):
        print(f"fold {fold + 1}/{num_folds}")
        fold_train_base = main_train_csv.iloc[train_index]
        fold_val_base = main_train_csv.iloc[val_index]

        fold_gn = offline_gn.iloc[train_index]
        fold_re = offline_re.iloc[train_index]
        fold_mu = offline_mu.iloc[train_index]

        fold_train_base.to_csv(read_r_rem(f'folds/fold_{fold + 1}_train_base.csv'), index=False)
        fold_val_base.to_csv(read_r_rem(f'folds/fold_{fold + 1}_val_base.csv'), index=False)
        fold_gn.to_csv(read_r_rem(f'folds/fold_{fold + 1}_train_gn.csv'), index=False)
        fold_re.to_csv(read_r_rem(f'folds/fold_{fold + 1}_train_re.csv'), index=False)
        fold_mu.to_csv(read_r_rem(f'folds/fold_{fold + 1}_train_mu.csv'), index=False)

    print("folds generated cleanly with full label distribution tracking arrays")

