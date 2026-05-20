import mynn as nn
import numpy as np
from struct import unpack
import gzip
import matplotlib.pyplot as plt
import pickle
from scipy.ndimage import rotate, shift
import numpy as np

def apply_small_rotation(images, max_angle=90):
    """
    images: shape (N, 28, 28)
    """
    rotated_images = np.zeros_like(images)
    for i in range(images.shape[0]):
        angle = np.random.uniform(-max_angle, max_angle)
        img_2d = images[i, :, :]
        rotated = rotate(img_2d, angle, reshape=False, order=1)
        rotated_images[i, :, :] = rotated
    return rotated_images

def apply_translation(images, max_shift=10):
    """
    images: shape (N, 28, 28)
    """
    translated_images = np.zeros_like(images)
    for i in range(images.shape[0]):
        shift_y = np.random.randint(-max_shift, max_shift+1)
        shift_x = np.random.randint(-max_shift, max_shift+1)
        img_2d = images[i, :, :]
        translated = shift(img_2d, (shift_y, shift_x), order=1, mode='constant', cval=0)
        translated_images[i, :, :] = translated
    return translated_images

def apply_gaussian_noise(images, std=0.3):
    """
    images: shape (N, 28, 28)
    """
    noise = np.random.normal(0, std, images.shape)
    noisy_images = images + noise
    noisy_images = np.clip(noisy_images, 0, 1)
    return noisy_images

def apply_all_transformations(images, max_angle=10, max_shift=2, noise_std=0.1):
    transformed = apply_small_rotation(images, max_angle)
    transformed = apply_translation(transformed, max_shift)
    transformed = apply_gaussian_noise(transformed, noise_std)
    return transformed

model = nn.models.Model_MLP()
model.load_model(r'.\best_models\base_lr3e-1.pickle')

test_images_path = r'.\dataset\MNIST\t10k-images-idx3-ubyte.gz'
test_labels_path = r'.\dataset\MNIST\t10k-labels-idx1-ubyte.gz'

with gzip.open(test_images_path, 'rb') as f:
    magic, num, rows, cols = unpack('>4I', f.read(16))
    test_imgs = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, 28, 28)
    
with gzip.open(test_labels_path, 'rb') as f:
    magic, num = unpack('>2I', f.read(8))
    test_labs = np.frombuffer(f.read(), dtype=np.uint8)

test_imgs = test_imgs / test_imgs.max()
test_imgs_original = test_imgs.reshape(test_imgs.shape[0], -1)  # shape: (N, 784)

test_imgs_2d = test_imgs  # shape: (N, 28, 28)

test_cases = {
    'Original': test_imgs_original,
    'Small Rotation': apply_small_rotation(test_imgs_2d.copy(), max_angle=10).reshape(test_imgs_2d.shape[0], -1),
    'Translation': apply_translation(test_imgs_2d.copy(), max_shift=3).reshape(test_imgs_2d.shape[0], -1),
    'Gaussian Noise': apply_gaussian_noise(test_imgs_2d.copy(), std=0.1).reshape(test_imgs_2d.shape[0], -1),
    'Rotation + Translation + Noise': apply_all_transformations(test_imgs_2d.copy(), max_angle=10, max_shift=3, noise_std=0.1).reshape(test_imgs_2d.shape[0], -1)
}

print("="*60)
print("MLP Model Performance on Different Transformations")
print("="*60)

for test_name, test_data in test_cases.items():
    logits = model(test_data)
    accuracy = nn.metric.accuracy(logits, test_labs)
    print(f"{test_name:30} Accuracy: {accuracy:.4f}")

    #print(f"\nConfusion Matrix for {test_name}:")
    #nn.metric.confusion_matrix(logits, test_labs)
    #print("-"*60)