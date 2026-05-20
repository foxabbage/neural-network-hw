import mynn as nn
import numpy as np
from struct import unpack
import gzip
import matplotlib.pyplot as plt
import pickle
from scipy.ndimage import rotate, shift
import numpy as np

def apply_small_rotation(images, max_angle=50):
    """
    images: shape (N, 1, 28, 28)
    """
    rotated_images = np.zeros_like(images)
    for i in range(images.shape[0]):
        angle = np.random.uniform(-max_angle, max_angle)
        img_2d = images[i, 0, :, :]
        rotated = rotate(img_2d, angle, reshape=False, order=1)
        rotated_images[i, 0, :, :] = rotated
    return rotated_images

def apply_translation(images, max_shift=10):
    """
    images: shape (N, 1, 28, 28)
    """
    translated_images = np.zeros_like(images)
    for i in range(images.shape[0]):
        shift_y = np.random.randint(-max_shift, max_shift+1)
        shift_x = np.random.randint(-max_shift, max_shift+1)
        img_2d = images[i, 0, :, :]
        translated = shift(img_2d, (shift_y, shift_x), order=1, mode='constant', cval=0)
        translated_images[i, 0, :, :] = translated
    return translated_images

def apply_gaussian_noise(images, std=0.1):
    """
    images: shape (N, 1, 28, 28)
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

test_images_path = r'.\dataset\MNIST\t10k-images-idx3-ubyte.gz'
test_labels_path = r'.\dataset\MNIST\t10k-labels-idx1-ubyte.gz'

with gzip.open(test_images_path, 'rb') as f:
    magic, num, rows, cols = unpack('>4I', f.read(16))
    test_imgs = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, 28, 28)
    
with gzip.open(test_labels_path, 'rb') as f:
    magic, num = unpack('>2I', f.read(8))
    test_labs = np.frombuffer(f.read(), dtype=np.uint8)

test_imgs = test_imgs / test_imgs.max()
test_imgs_original = test_imgs[:, np.newaxis, :, :]

def visualize_transformations(original_images, num_examples=5):
    fig, axes = plt.subplots(5, num_examples, figsize=(15, 12))
    
    for i in range(num_examples):
        axes[0, i].imshow(original_images[i, 0, :, :], cmap='gray')
        axes[0, i].axis('off')
        if i == 0:
            axes[0, i].set_ylabel('Original', fontsize=12)
    
    rotated = apply_small_rotation(original_images.copy(), max_angle=10)
    for i in range(num_examples):
        axes[1, i].imshow(rotated[i, 0, :, :], cmap='gray')
        axes[1, i].axis('off')
        if i == 0:
            axes[1, i].set_ylabel('Rotation', fontsize=12)
    
    translated = apply_translation(original_images.copy(), max_shift=3)
    for i in range(num_examples):
        axes[2, i].imshow(translated[i, 0, :, :], cmap='gray')
        axes[2, i].axis('off')
        if i == 0:
            axes[2, i].set_ylabel('Translation', fontsize=12)
    
    noisy = apply_gaussian_noise(original_images.copy(), std=0.1)
    for i in range(num_examples):
        axes[3, i].imshow(noisy[i, 0, :, :], cmap='gray')
        axes[3, i].axis('off')
        if i == 0:
            axes[3, i].set_ylabel('Gaussian Noise', fontsize=12)
    
    mixed = apply_all_transformations(original_images.copy(), max_angle=10, max_shift=3, noise_std=0.1)
    for i in range(num_examples):
        axes[4, i].imshow(mixed[i, 0, :, :], cmap='gray')
        axes[4, i].axis('off')
        if i == 0:
            axes[4, i].set_ylabel('Mixed', fontsize=12)
    
    plt.suptitle('Example of Transformed MNIST Images', fontsize=14)
    plt.tight_layout()
    plt.savefig("./figs/robustness.png")

visualize_transformations(test_imgs_original[:5], num_examples=5)