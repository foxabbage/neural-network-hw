# codes to make visualization of your weights.
import mynn as nn
import matplotlib.pyplot as plt

model = nn.models.Model_MLP()
model.load_model(r'.\best_models\base_lr3e-1.pickle')

mats = []
mats.append(model.layers[0].params['W'])
mats.append(model.layers[4].params['W'])

_, axes = plt.subplots(16, 16, figsize=(10,10))
axes = axes.flatten()
for i in range(256):
    axes[i].matshow(mats[0].T[i].reshape(28,28))
    axes[i].axis('off')
plt.savefig("./figs/mlp_mat1.png")

plt.matshow(mats[1])
plt.axis('off')
plt.savefig("./figs/mlp_mat2.png")