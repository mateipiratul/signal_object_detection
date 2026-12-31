import os

# this is simply for rerouting paths for kaggle
DATASET_ROOT = 'data/'
DATASET_ROOT_REM = 'data_rem/'
WORKING_ROOT = ''

# initial dataset redirect
def read_r(path):
    return os.path.join(DATASET_ROOT, path)

# working directory redirect
def read_rw(path):
    return os.path.join(WORKING_ROOT, path)

# remastered dataset redirect
def read_r_rem(path):
    return os.path.join(DATASET_ROOT_REM, path)
