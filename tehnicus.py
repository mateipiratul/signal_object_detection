from torch.utils.data import ConcatDataset
from signal_dataset import SignalDataset, SignalDatasetRem
from utils import read_rw, read_r_rem, read_r
from organizer import orchestration
from plotters import Plotters
from model_architectures import *
from losses import FocalLoss
import os

"""
this doesnt even matter just a wrapper to look good since the code needs to be working
"""
class Tehnicus:
    def __init__(self, model_name: str, model, criterion, optimizer, scheduler, aug_data=None, rem=False):
        if aug_data is None:
            aug_data = []
        self.model_name = model_name
        if os.path.isdir(read_rw(f'models/{self.model_name}')):
            print(f"model '{self.model_name}' already exists, skipping...")
            return

        foobar = input("want to start training? type 'y' to continue: ")
        if foobar != 'y':
            return

        if not rem:
            # initialize the base training set, validation set
            train_bs = SignalDataset(csv_file=read_r('base_train.csv'), img_dir=read_r('train'))
            val_dataset = SignalDataset(csv_file=read_r('val.csv'), img_dir=read_r('train'))

            # aug_data may be none or a list of folder names that contain augmented data
            aug_dataset = [SignalDataset(csv_file=read_r(f'{aug_data[i]}.csv'), img_dir=read_r(f'{aug_data[i]}')) for i in range(len(aug_data))]
        else:
            train_bs = SignalDatasetRem(csv_file=read_r_rem('folds/fold_1_train_base.csv'), img_dir=read_r_rem('train'))
            val_dataset = SignalDatasetRem(csv_file=read_r_rem('folds/fold_1_val_base.csv'), img_dir=read_r_rem('train'))
            aug_dataset = [SignalDatasetRem(csv_file=read_r_rem(f'folds/fold_1_train_{aug_data[i]}.csv'), img_dir=read_r_rem(f'train_{aug_data[i]}')) for i in range(len(aug_data))]


        # define full training dataset
        full_train_dataset = ConcatDataset([train_bs, *aug_dataset])

        # orchestrate the model
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler

        orchestration(model=self.model, criterion=self.criterion, optimizer=self.optimizer, scheduler=self.scheduler, training_set=full_train_dataset, validation_set=val_dataset, model_name=self.model_name, rem=rem)

    def plot_model_results(self):
        plotter = Plotters(self.model_name)
        plotter.plot_all()

class TehniWrapper:
    def __init__(self):
        self.aug_1 = ['train_gn_1', 'train_re_1']
        self.aug_2 = ['train_gn_2', 'train_re_2']

    def nano_alpha(self):
        model_ = SignalCounterCNN4(num_classes=5, dropout=0.4)
        optimizer_ = torch.optim.Adam(model_.parameters(), lr=0.0005)
        nano_alpha = Tehnicus(model_name='nanotehnicus_alpha', model=model_, criterion=nn.CrossEntropyLoss(), optimizer=optimizer_, scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer_, mode='max', factor=0.5, patience=3))

    def nano_alpha_rem(self):
        model_ = SignalCounterCNN4(num_classes=5, dropout=0.5)
        optimizer_ = torch.optim.Adam(model_.parameters(), lr=0.0005)
        nano_alpha_rem = Tehnicus(model_name='nanotehnicus_alpha_rem', model=model_, criterion=nn.CrossEntropyLoss(), optimizer=optimizer_, scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer_, mode='max', factor=0.5, patience=3))

    def nano_beta(self):
        model_ = SignalCounterCNN4(num_classes=5, dropout=0.5)
        optimizer_ = torch.optim.Adam(model_.parameters(), lr=0.00045)
        nano_beta_rem = Tehnicus(model_name='nanotehnicus_beta', model=model_, criterion=nn.CrossEntropyLoss(), optimizer=optimizer_, scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer_, mode='max', factor=0.5, patience=3), aug_data=self.aug_1)

    def nano_beta_rem(self):
        model_ = SignalCounterCNN4(num_classes=5, dropout=0.5)
        optimizer_ = torch.optim.Adam(model_.parameters(), lr=0.00045)
        nano_beta_rem = Tehnicus(model_name='nanotehnicus_beta_rem', model=model_, criterion=nn.CrossEntropyLoss(),optimizer=optimizer_, scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer_, mode='max', factor=0.5, patience=3), aug_data=self.aug_2)

    def mini(self):
        model_ = SignalCounterCNN5(num_classes=5, activation='relu', dropout1=0.33, dropout2=0.33, pool4_kernel=2)
        optimizer_ = torch.optim.Adam(model_.parameters(), lr=0.0005)
        mini = Tehnicus(model_name='minitehnicus', model=model_, criterion=nn.CrossEntropyLoss(), optimizer=optimizer_,scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer_, mode='max', factor=0.47, patience=4), aug_data=[*self.aug_1, 'train_cj_1'])

    def mini_fit(self):
        model_ = SignalCounterCNN5(num_classes=5, activation='relu', dropout1=0.45, dropout2=0.45, pool4_kernel=2)
        optimizer_ = torch.optim.Adam(model_.parameters(), lr=0.00045)
        mini_fit = Tehnicus(model_name='minitehnicus_fit', model=model_, criterion=nn.CrossEntropyLoss(), optimizer=optimizer_, scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer_, mode='max', factor=0.45, patience=4), aug_data=self.aug_2)

    def poli(self):
        model_ = SignalCounterCNN5(num_classes=5, activation='leaky_relu', dropout1=0.33, dropout2=0.33, pool4_kernel=2)
        optimizer_ = torch.optim.Adam(model_.parameters(), lr=0.0005)
        poli = Tehnicus(model_name='politehnicus', model=model_, criterion=nn.CrossEntropyLoss(), optimizer=optimizer_, scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer_, mode='max', factor=0.5, patience=3), aug_data=[*self.aug_1, 'train_cj_1'])

    def poli_fit(self):
        model_ = SignalCounterCNN5(num_classes=5, activation='leaky_relu', dropout1=0.5, dropout2=0.45, pool4_kernel=(1, 2))
        optimizer_ = torch.optim.Adam(model_.parameters(), lr=0.0005)
        poli_fit = Tehnicus(model_name='politehnicus_fit', model=model_, criterion=FocalLoss(), optimizer=optimizer_, scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer_, mode='max', factor=0.5, patience=4), aug_data=['gn', 'mu', 're'], rem=True)

    def filo(self):
        model_ = SignalResNet(image_channels=3, num_classes=5, base_size=32, block_mode='standard', pooling_mode='avg', dropout_rate=0.5)
        optimizer_ = torch.optim.Adam(model_.parameters(), lr=3e-4, weight_decay=1e-3)
        filo = Tehnicus(model_name='filotehnicus', model=model_, criterion=FocalLoss(gamma=1.67, label_smoothing=0.0), optimizer=optimizer_, scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer_, mode='max', factor=0.45, patience=4), aug_data=['gn', 'mu', 're'], rem=True)

    def teo(self):
        model_ = SignalResNet(image_channels=3, num_classes=5, base_size=32, block_mode='asymmetric', pooling_mode='multiscale_cat', dropout_rate=0.33)
        optimizer_ = torch.optim.AdamW(model_.parameters(), lr=5e-4, weight_decay=1e-4)
        teo = Tehnicus(model_name='teotehnicus', model=model_, criterion=FocalLoss(num_classes=5, gamma=1.13, label_smoothing=0.067), optimizer=optimizer_, scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_, T_max=42, eta_min=1e-6), aug_data=['gn', 'mu', 're'], rem=True)

    def run_all_models(self):
        self.nano_alpha()
        self.nano_alpha_rem()
        self.nano_beta()
        self.nano_beta_rem()
        self.mini()
        self.mini_fit()
        self.poli()
        self.poli_fit()
        self.filo()
        self.teo()

