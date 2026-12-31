import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import json
from utils import *

def plot_data_distribution(csv_file: str, target_plot: str = 'init_data_dist'):
    # this was just for the initial dataset
    dataset = pd.read_csv(read_rw(f'data/{csv_file}'))
    label_counts = dataset['label'].value_counts().sort_index()

    plt.figure(figsize=(10, 5))
    plt.bar(label_counts.index, label_counts.values)
    plt.xlabel('label')
    plt.ylabel('count')
    plt.title('distribution of labels in dataset')
    plt.savefig(read_rw(f'results/{target_plot}.png'))
    plt.close()

def plot_all_data_partitions(csv_files: list):
    datasets = [(csv_file, len(pd.read_csv(read_rw(f'data/{csv_file}')).index)) for csv_file in csv_files]
    # this plot was specifically done for the first generation of the dataset
    plt.figure(figsize=(10, 6))
    plt.bar([dataset[0] for dataset in datasets], [dataset[1] for dataset in datasets])
    plt.xlabel('dataset')
    plt.ylabel('number of samples')
    plt.title('number of samples in each dataset')
    plt.savefig(read_rw(f'results/data_partitions.png'))
    plt.close()

def plot_all_models():
    model_list = os.listdir(read_rw('models/'))
    for model in model_list:
        plotter = Plotters(model)
        plotter.plot_all()

def plot_info_data():
    csv_files_ = os.listdir(read_rw('data/'))
    plot_all_data_partitions(csv_files_)
    plot_data_distribution('train.csv')

class Plotters:
    # extracts and plots data from json files
    def __init__(self, model_name):
        self.model_name = model_name
        os.makedirs(read_rw(f'results/'), exist_ok=True)
        os.makedirs(read_rw(f'results/{self.model_name}'), exist_ok=True)
        if not os.path.isfile(read_rw(f'models/{self.model_name}/{self.model_name}_metrics.json')):
            raise Exception(f'no metrics file found for model {self.model_name}')
        else:
            with open(read_rw(f'models/{self.model_name}/{self.model_name}_metrics.json'), 'r') as f:
                self.history = list(json.load(f).values())

    # helper plots the confusion matrix for a single epoch
    def plot_confusion_matrix(self, confs_mat, epoch):
        plt.figure(figsize=(8, 6))
        classes = np.arange(1, 6)
        sns.heatmap(confs_mat, annot=True, fmt='d', cmap='Oranges', xticklabels=classes, yticklabels=classes)
        plt.ylabel('actual signals')
        plt.xlabel('predicted signals')
        plt.title(f'validation confusion matrix (epoch {epoch})')

        plt.savefig(read_rw(f'results/{self.model_name}/conf_matrix_epoch_{epoch}.png'))
        plt.close()

    # computes bunch of plots for model evolution
    def plot_cm_fromjson(self):
        for i, epoch_cp in enumerate(self.history):
            if (i + 1) % 5 == 0:
                self.plot_confusion_matrix(epoch_cp['confusion_matrix'], i)

    # plot both training and validation losses
    def plot_losses_fromjson(self):
        train_losses = [epoch_cp['train_loss'] for epoch_cp in self.history]
        val_losses = [epoch_cp['val_loss'] for epoch_cp in self.history]

        plt.figure(figsize=(10, 6))
        plt.plot(train_losses, label='train loss', color='blue')
        plt.plot(val_losses, label='validation loss', color='red')
        plt.xlabel('epoch')
        plt.ylabel('loss')
        plt.title('training and validation loss')
        plt.legend()
        plt.savefig(read_rw(f'results/{self.model_name}/losses.png'))
        plt.close()

    # plot both training and validation accuracies
    def plot_acc_fromjson(self):
        train_acc = [epoch_cp['train_acc'] for epoch_cp in self.history]
        val_acc = [epoch_cp['val_acc'] for epoch_cp in self.history]

        plt.figure(figsize=(10, 6))
        plt.plot(train_acc, label='train accuracy', color='blue')
        plt.plot(val_acc, label='validation accuracy', color='red')
        plt.xlabel('epoch')
        plt.ylabel('accuracy')
        plt.title('training and validation accuracy')
        plt.legend()
        plt.savefig(read_rw(f'results/{self.model_name}/accuracies.png'))
        plt.close()

    def plot_lr_fromjson(self):
        lr_list = [epoch_cp['learning_rate'] for epoch_cp in self.history]

        plt.figure(figsize=(10, 6))
        plt.plot(lr_list, label='learning rate', color='blue')
        plt.xlabel('epoch')
        plt.ylabel('learning rate')
        plt.title('learning rate across training')
        plt.legend()
        plt.savefig(read_rw(f'results/{self.model_name}/lr.png'))
        plt.close()

    # beautify classification report
    def class_rep_beauty_fromjson(self):
        # only get final epoch report
        final_epoch = self.history[-1]
        num_of_epochs = len(self.history)
        class_rep_dict = final_epoch['classification_report']

        df = pd.DataFrame(class_rep_dict).transpose()
        plot_df = df.drop(columns=['support'])

        plt.figure(figsize=(8, 6))
        sns.heatmap(plot_df, annot=True, cmap='Blues', vmin=0.0, vmax=1.0)
        plt.title(f"classification report (epoch {num_of_epochs})")
        plt.savefig(read_rw(f'results/{self.model_name}/class_report_heatmap.png'))
        plt.close()

    def plot_all(self):
        self.plot_losses_fromjson()
        self.plot_cm_fromjson()
        self.plot_acc_fromjson()
        self.plot_lr_fromjson()
        self.class_rep_beauty_fromjson()
