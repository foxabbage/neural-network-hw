import pickle
import numpy as np
import matplotlib.pyplot as plt

with open("./best_models_cnn/cnn_lr2e-1.pickle", 'rb') as f:
    data = pickle.load(f)

conv_configs = data[0]
fc_configs = data[1]
conv_params_dict = data[5]
fc_params_dict = data[6]

for layer_idx, params in enumerate(conv_params_dict['conv']):
    W = params['W']
    out_c = W.shape[0]
    k = W.shape[2]
    
    if W.shape[1] > 1:
        W_vis = W.mean(axis=1)
    else:
        W_vis = W[:, 0]
    
    n = int(np.ceil(np.sqrt(out_c)))
    fig, axes = plt.subplots(n, n, figsize=(10, 10))
    axes = axes.flatten()
    
    for i in range(out_c):
        axes[i].matshow(W_vis[i], cmap='viridis')
        axes[i].axis('off')
    
    for i in range(out_c, len(axes)):
        axes[i].axis('off')

    plt.tight_layout()
    plt.savefig(f"./figs/cnn_conv{layer_idx+1}.png", dpi=150, bbox_inches='tight')

if len(fc_params_dict['fc']) >= 1:
    fc1_W = fc_params_dict['fc'][0]['W']

    if fc1_W.shape[0] == 784 and fc1_W.shape[1] == 64:
        fc1_W = fc1_W.T
    
    n_neurons = 64
    
    fig, axes = plt.subplots(8, 8, figsize=(10, 10))
    axes = axes.flatten()
    
    for i in range(n_neurons):
        neuron_weights = fc1_W[i].reshape(28, 28)
        axes[i].matshow(neuron_weights)
        axes[i].axis('off')
    
    for i in range(n_neurons, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig("./figs/fc1_neurons.png", dpi=150, bbox_inches='tight')

if len(fc_params_dict['fc']) >= 2:
    fc2_W = fc_params_dict['fc'][1]['W']
    plt.matshow(fc2_W)
    plt.axis('off')
    plt.savefig("./figs/fc2_matrix.png", dpi=150, bbox_inches='tight')
