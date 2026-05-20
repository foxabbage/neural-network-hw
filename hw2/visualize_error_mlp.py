import mynn as nn
import numpy as np
from struct import unpack
import gzip
import matplotlib.pyplot as plt
import pickle

model = nn.models.Model_MLP()
model.load_model(r'.\best_models\base_lr3e-1.pickle')

test_images_path = r'.\dataset\MNIST\t10k-images-idx3-ubyte.gz'
test_labels_path = r'.\dataset\MNIST\t10k-labels-idx1-ubyte.gz'

with gzip.open(test_images_path, 'rb') as f:
        magic, num, rows, cols = unpack('>4I', f.read(16))
        test_imgs=np.frombuffer(f.read(), dtype=np.uint8).reshape(num, 28, 28)
    
with gzip.open(test_labels_path, 'rb') as f:
        magic, num = unpack('>2I', f.read(8))
        test_labs = np.frombuffer(f.read(), dtype=np.uint8)

test_imgs = test_imgs / test_imgs.max()

test_imgs_input = test_imgs.reshape(test_imgs.shape[0], -1)  # [num_samples, 784]

logits = model(test_imgs_input)
predictions = np.argmax(logits, axis=1)

error_indices = np.where(predictions != test_labs)[0]
num_examples = min(5, len(error_indices))
selected_errors = error_indices[:num_examples]
fig, axes = plt.subplots(1, num_examples, figsize=(3*num_examples, 3))
if num_examples == 1:
    axes = [axes]

for i, idx in enumerate(selected_errors):
    axes[i].imshow(test_imgs[idx], cmap='gray')
    axes[i].set_title(f'True: {test_labs[idx]}\nPred: {predictions[idx]}', 
                      fontsize=12, color='red')
    axes[i].axis('off')

plt.suptitle('Misclassified Examples - MLP Model', fontsize=16)
plt.tight_layout()
plt.savefig("./figs/mlp_error.png")