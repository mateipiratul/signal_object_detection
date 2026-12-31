from sklearn.model_selection import train_test_split
from signal_dataset import SignalDataset
from augmenter import SignalDatasetAugmentation, create_rem_dataset, kfold_gen
from plotters import *
from tehnicus import TehniWrapper

def define_split():
    # load original dataset
    full_df = pd.read_csv(read_r('train.csv'))

    # split 80/20 permanently
    train_df, val_df = train_test_split(full_df, test_size=0.2, random_state=42, stratify=full_df['label'])

    # save as isolated files
    train_df.to_csv(read_r('base_train.csv'), index=False)
    val_df.to_csv(read_r('val.csv'), index=False)

def augment_dataset():
    # augmenting the initial dataset
    init_dataset = SignalDataset(csv_file=read_r('base_train.csv'), img_dir=read_r('train'))
    augmenter = SignalDatasetAugmentation(init_dataset, iteration=1)

    augmenter.apply_gaussian_noise(sigma=0.1)
    augmenter.apply_random_erasing(scale=(0.005, 0.04), ratios=((4.0, 12.0), (0.08, 0.25)))
    augmenter.apply_color_jitter()

    augmenter.iteration = 2
    augmenter.apply_gaussian_noise(sigma=0.167)
    augmenter.apply_random_erasing(scale=(0.01, 0.045), ratios=((4.0, 12.0), (0.08, 0.25)))
    augmenter.apply_mixup(alpha=0.167)

def run_all_models():
    print("this is just for display, don't actually run it")
    foo = input("do you want to run all models? (y/n)")
    if foo != 'y':
        return
    TehniWrapper().run_all_models()

def plot_everything():
    plot_info_data()
    plot_all_models()

def main():
    # define the data
    define_split()
    augment_dataset()

    # create remastered dataset
    create_rem_dataset()
    kfold_gen()

    # run all models for some reason
    run_all_models()

    # plot everything at once
    plot_everything()

    print("work is done, go to sleep")

if __name__ == "__main__":
    print("this is just boilerplate code, hello world")
    print("not everything is added here, please check 'model_architectures.py' for every model")
    main()
