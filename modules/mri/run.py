import numpy as np

y = np.load("../../saved_models/mri/features/train_labels.npy")

print(np.unique(y, return_counts=True))