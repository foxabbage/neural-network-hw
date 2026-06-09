import torch
import torch.nn as nn

class PreActivationBasicBlock(nn.Module):
    """
    Pre-activation ResNet Basic Block
    """
    def __init__(self, in_channels, out_channels, stride=1, activation=nn.ReLU):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.act1 = activation()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 
                               kernel_size=3, stride=stride, 
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act2 = activation()
        self.conv2 = nn.Conv2d(out_channels, out_channels, 
                               kernel_size=3, stride=1, 
                               padding=1, bias=False)
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, 
                                        kernel_size=1, stride=stride, 
                                        bias=False)
        else:
            self.shortcut = None
        self.stride = stride
        
    def forward(self, x):
        identity = x
        out = self.bn1(x)
        out = self.act1(out)
        out = self.conv1(out)
        out = self.bn2(out)
        out = self.act2(out)
        out = self.conv2(out)
        if self.shortcut is not None:
            identity = self.shortcut(x)
        out += identity
        return out

class CIFAR10Res(nn.Module):
    def __init__(self, input_channels, classes, res_config=None, activation_name="relu"):
        """
        Args:
            input_channels: Number of input channels (e.g., 3 for RGB)
            classes: Number of output classes (e.g., 10 for CIFAR-10)
            res_config: List of dictionaries with keys: 'in_channels', 'out_channels', 'stride'
                       If None, wait for loading.
            activation: Activation function name(default:relu)
        """
        super().__init__()
        
        self.input_channels = input_channels
        self.classes = classes
        self.res_config = res_config

        if self.res_config is not None:
            self._build_model(input_channels, classes, res_config, activation_name)

    def _get_activation(self, activation_name):
        self.activation_name = activation_name
        act = self.activation_name.strip().lower()
        if act == "relu":
            self.activation = nn.ReLU
        if act == "sigmoid":
            self.activation = nn.Sigmoid
        if act == "gelu":
            self.activation = nn.GELU
        if act == "leaky":
            self.activation = nn.LeakyReLU

    def _build_model(self, input_channels, classes, res_config, activation_name, initialize=True):
        self._get_activation(activation_name)
        conv1_out = res_config[0]['in_channels']
        self.conv1 = nn.Conv2d(input_channels, conv1_out, kernel_size=3, stride=1, padding=1, bias=False)
        
        self.blocks = nn.ModuleList()
        current_in_channels = conv1_out
        
        for block_config in res_config:
            in_ch = block_config['in_channels']
            out_ch = block_config['out_channels']
            stride = block_config.get('stride', 1)
            assert current_in_channels == in_ch, f"Channel mismatch: expected {current_in_channels}, got {in_ch}"
            block = PreActivationBasicBlock(in_ch, out_ch, stride, self.activation)
            self.blocks.append(block)
            current_in_channels = out_ch
        
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(current_in_channels, classes)

        if initialize:
            self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        x = self.conv1(x)
        for block in self.blocks:
            x = block(x)
        x = self.avg_pool(x)
        x = self.flatten(x)
        x = self.fc(x)
        
        return x
    
    def save_model(self, filepath):
        """
        Save model weights and configuration to a .pth file
        """
        checkpoint = {
            'model_state_dict': self.state_dict(),
            'res_config': self.res_config,
            'input_channels': self.input_channels,
            'classes': self.classes,
            'activation_name': self.activation_name
        }
        torch.save(checkpoint, filepath)
    
    def load_model(self, filepath, device=torch.device("cuda")):
        """
        Load model from a .pth file
        """
        checkpoint = torch.load(filepath, weights_only=True, map_location=device)
        self._build_model(
            input_channels=checkpoint['input_channels'],
            classes=checkpoint['classes'],
            res_config=checkpoint['res_config'],
            activation_name=checkpoint['activation_name'],
            initialize=False
        )
        self.load_state_dict(checkpoint['model_state_dict'])
