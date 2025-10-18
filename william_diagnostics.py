import h5py 
import numpy as np

file_path = 'cassava_autoencoder.h5'

try:
    with h5py.File(file_path, 'r') as f:
        # List all groups
        print("Keys: %s" % f.keys())
        if 'labels' in f.keys():
            labels = f['labels'][:]

            unique_labels, counts = np.unique(labels, return_counts=True)
            print("Label distribution:")
            for label, count in zip(unique_labels, counts):
                print(f"Label {label}: {count} instances")
except:
    pass