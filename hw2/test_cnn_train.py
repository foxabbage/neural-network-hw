# train_cnn_mnist.py
import mynn as nn
from draw_tools.plot import plot
import numpy as np
from struct import unpack
import gzip
import matplotlib.pyplot as plt
import pickle

# fixed seed for experiment
np.random.seed(309)

train_images_path = r'.\dataset\MNIST\train-images-idx3-ubyte.gz'
train_labels_path = r'.\dataset\MNIST\train-labels-idx1-ubyte.gz'

with gzip.open(train_images_path, 'rb') as f:
    magic, num, rows, cols = unpack('>4I', f.read(16))
    train_imgs = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, 28, 28)  # 保持2D形状用于CNN
    
with gzip.open(train_labels_path, 'rb') as f:
    magic, num = unpack('>2I', f.read(8))
    train_labs = np.frombuffer(f.read(), dtype=np.uint8)

idx = np.random.permutation(np.arange(num))

train_imgs = train_imgs[idx]
train_labs = train_labs[idx]
valid_imgs = train_imgs[:10000]
valid_labs = train_labs[:10000]
train_imgs = train_imgs[10000:]
train_labs = train_labs[10000:]

train_imgs = train_imgs / 255.0
valid_imgs = valid_imgs / 255.0

train_imgs = train_imgs[:, np.newaxis, :, :]
valid_imgs = valid_imgs[:, np.newaxis, :, :]

conv_configs = [
    {
        'in_channels': 1,
        'out_channels': 4,
        'kernel_size': 3,
        'stride': 2,
        'padding': 1
    },
    {
        'in_channels': 4,
        'out_channels': 16,
        'kernel_size': 3,
        'stride': 2,
        'padding': 1
    }
]

flatten_dim = 16 * 7 * 7

fc_configs = [
    {'in_dim': flatten_dim, 'out_dim': 64},
    {'in_dim': 64, 'out_dim': 10}
]

lr = [1e-2, 1e-1, 2e-1, 3e-1]
name = ["cnn_lr1e-2", "cnn_lr1e-1", "cnn_lr2e-1", "cnn_lr3e-1"]
for i in range(len(lr)):
    cnn_model = nn.models.Model_CNN(
        conv_configs=conv_configs,
        fc_configs=fc_configs,
        act_func='ReLU',
        #conv_lambda_list=[1e-4, 1e-4],
        #fc_lambda_list=[1e-4, 1e-4]
    )


    #optimizer = nn.optimizer.MomentGD(0.05, cnn_model, 0.9)
    optimizer = nn.optimizer.SGD(lr[i], cnn_model)

    scheduler = nn.lr_scheduler.MultiStepLR(
        optimizer=optimizer, 
        milestones=[800, 2400, 4000], 
        gamma=0.5
    )

    loss_fn = nn.op.MultiCrossEntropyLoss(
        model=cnn_model, 
        max_classes=train_labs.max() + 1
    )

    runner = nn.runner.RunnerM(
        cnn_model, 
        optimizer, 
        nn.metric.accuracy, 
        loss_fn, 
        scheduler=scheduler
    )

    runner.train(
        [train_imgs, train_labs], 
        [valid_imgs, valid_labs], 
        num_epochs=5, 
        log_iters=100, 
        save_dir=r'./best_models_cnn',
        model_name=f"{name[i]}.pickle",
        verbose = False
    )

    _, axes = plt.subplots(1, 2)
    axes.reshape(-1)
    _.set_tight_layout(1)
    plot(runner, axes)
    plt.suptitle('CNN Model')
    plt.savefig(f"./figs/{name[i]}")
