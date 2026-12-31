import pandas as pd
import torch
import os
from torch.utils.data import DataLoader
from utils import read_r, read_rw, read_r_rem
from signal_dataset import SignalDataset, SignalDatasetRem
from model_trainer import ModelTrainer, ModelTrainerRem
import json

# the final form for the submission generation includes both types of datasets
def generate_submission(model, model_name, csv_submit_name, rem=False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    os.makedirs(read_rw('submissions'), exist_ok=True)
    stats_path = read_rw(f'models/{model_name}/norm_stats.json')

    with open(stats_path, 'r') as f:
        stats = json.load(f)
        train_mean = stats['mean']
        train_std = stats['std']
        print(f"mean: {train_mean} | std: {train_std}")

    if rem:
        test_csv_path = read_r_rem('test.csv')
        test_img_dir = read_r_rem('test')
        test_dataset = SignalDatasetRem(csv_file=test_csv_path, img_dir=test_img_dir, is_test=True, normalize=True, mean=train_mean, std=train_std)
    else:
        test_csv_path = read_r('test.csv')
        test_img_dir = read_r('test')
        test_dataset = SignalDataset(csv_file=test_csv_path, img_dir=test_img_dir, is_test=True, normalize=True, mean=train_mean, std=train_std)

    # now either way the dataset is loaded just fine
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    results = []

    # since we test, no gradient calculation is involved
    with torch.no_grad():
        # just iterate through all test samples
        for images, img_names in test_loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)

            # since predictions are 0-indexed
            predicted = predicted + 1

            for name, pred in zip(img_names, predicted):
                results.append({'id': name, 'label': pred.item()})

    # submission file boilerplate
    submission_df = pd.DataFrame(results)
    submission_df.to_csv(read_rw(f'submissions/{csv_submit_name}.csv'), index=False)
    print(f"submission saved to 'submissions/{csv_submit_name}.csv'")

def orchestration(model, criterion, optimizer, scheduler, training_set, validation_set, model_name: str = "model_", epoch_count: int = 33, batch_size: int = 64, gen_sub=True, rem=False):
    # make sure models dir exist before any change
    os.makedirs(read_rw('models'), exist_ok=True)
    os.makedirs(read_rw(f'models/{model_name}'), exist_ok=True)

    # calculate and save normalization stats from the base training dataset

    mean, std = training_set.fetch_dataset_meanstd(num_channels=3)

    stats = {'mean': mean, 'std': std}
    with open(read_rw(f'models/{model_name}/norm_stats.json'), 'w') as f:
        json.dump(stats, f)
    print(f"stats saved to 'models/{model_name}/norm_stats.json'")

    # doesnt even matter if the datasets are remastered or not
    # need prefabricated loaders for diese this also multiprocess safe so good
    train_loader = DataLoader(training_set, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(validation_set, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    if rem: trainer = ModelTrainerRem(model, train_loader, val_loader, criterion, optimizer, scheduler, "cuda")
    else: trainer = ModelTrainer(model, train_loader, val_loader, criterion, optimizer, scheduler, "cuda")
    trainer.fit(epochs=epoch_count, model_name=model_name)

    if gen_sub:
        model.load_state_dict(torch.load(read_rw(f'models/{model_name}/{model_name}.pth')))
        generate_submission(model, model_name, rem=rem, csv_submit_name=model_name)

