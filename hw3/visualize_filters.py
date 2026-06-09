from torchconvview import plot_conv, plot_conv_rgb
import matplotlib.pyplot as plt
from CIFAR10_model import CIFAR10Res
import torch

model_path = "./models/low_wd.pth"
#device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CIFAR10Res(input_channels=3, classes=10, res_config=None)
model.load_model(model_path, device=torch.device("cpu"))
#model.to(device)
model.eval()

#plot_conv_rgb(model.conv1.weight)
#plt.title('First Layer RGB Filters (Input Channels: R,G,B)')
#plt.savefig('./results/layer1_filters_rgb.png', dpi=300, bbox_inches='tight')

for idx, block in enumerate(model.blocks):
    if idx > 4:
        continue
    plot_conv(block.conv1.weight)
    plt.title(f'Block {idx} Conv1 Filters low wd')
    plt.savefig(f'./results/block{idx}_conv1_filters_lowwd.png', dpi=300, bbox_inches='tight')
