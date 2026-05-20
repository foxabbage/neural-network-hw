from .op import *
import pickle

class Model_MLP(Layer):
    """
    A model with linear layers. We provied you with this example about a structure of a model.
    size_list: [], including input_dim and output_dim.
    """
    def __init__(self, size_list=None, act_func=None, lambda_list=None, dropout=False):
        self.size_list = size_list
        self.act_func = act_func
        self.dropout = dropout

        if size_list is not None and act_func is not None:
            self.layers = []
            for i in range(len(size_list) - 1):
                layer = Linear(in_dim=size_list[i], out_dim=size_list[i + 1])
                if lambda_list is not None:
                    layer.weight_decay = True
                    layer.weight_decay_lambda = lambda_list[i]
                if act_func == 'Logistic':
                    raise NotImplementedError
                elif act_func == 'ReLU':
                    layer_f = ReLU(dropout=dropout)
                self.layers.append(layer)
                if i < len(size_list) - 2:
                    self.layers.append(layer_f)

    def __call__(self, X, dropout=True):
        return self.forward(X, dropout)

    def forward(self, X, dropout=True):
        assert self.size_list is not None and self.act_func is not None, 'Model has not initialized yet. Use model.load_model to load a model or create a new model with size_list and act_func offered.'
        outputs = X
        for layer in self.layers:
            if hasattr(layer, "dropout"):
                outputs = layer(outputs, dropout=dropout)
            else:
                outputs = layer(outputs)
        return outputs

    def backward(self, loss_grad):
        grads = loss_grad
        for layer in reversed(self.layers):
            grads = layer.backward(grads)
        return grads

    def load_model(self, param_list):
        with open(param_list, 'rb') as f:
            param_list = pickle.load(f)
        self.size_list = param_list[0]
        self.act_func = param_list[1]

        self.layers = []
        for i in range(len(self.size_list) - 1):
            layer = Linear(in_dim=self.size_list[i], out_dim=self.size_list[i + 1])
            layer.W = param_list[i + 2]['W']
            layer.b = param_list[i + 2]['b']
            layer.params['W'] = layer.W
            layer.params['b'] = layer.b
            layer.weight_decay = param_list[i + 2]['weight_decay']
            layer.weight_decay_lambda = param_list[i+2]['lambda']
            if self.act_func == 'Logistic':
                raise NotImplemented
            elif self.act_func == 'ReLU':
                layer_f = ReLU()
            self.layers.append(layer)
            if i < len(self.size_list) - 2:
                self.layers.append(layer_f)
        
    def save_model(self, save_path):
        param_list = [self.size_list, self.act_func]
        for layer in self.layers:
            if layer.optimizable:
                param_list.append({'W' : layer.params['W'], 'b' : layer.params['b'], 'weight_decay' : layer.weight_decay, 'lambda' : layer.weight_decay_lambda})
        
        with open(save_path, 'wb') as f:
            pickle.dump(param_list, f)
        

class Model_CNN(Layer):
    """
    A model with conv2D layers and fully connected layers.
    Separate parameters for conv layers and fc layers.
    
    Parameters format example:
        conv_configs = [
            {'in_channels': 3, 'out_channels': 16, 'kernel_size': 3, 'stride': 1, 'padding': 1},
            {'in_channels': 16, 'out_channels': 32, 'kernel_size': 3, 'stride': 1, 'padding': 1}
        ]
        fc_configs = [
            {'in_dim': 32*7*7, 'out_dim': 128},
            {'in_dim': 128, 'out_dim': 10}
        ]
        act_func = 'ReLU'  # or 'Logistic'
        conv_lambda_list = [0.0005, 0.0005]
        fc_lambda_list = [0.0005, 0.0005]
    """
    
    def __init__(self, conv_configs=None, fc_configs=None, act_func='ReLU',
                 conv_lambda_list=None, fc_lambda_list=None):
        self.conv_configs = conv_configs
        self.fc_configs = fc_configs
        self.act_func = act_func
        self.conv_lambda_list = conv_lambda_list or []
        self.fc_lambda_list = fc_lambda_list or []
        
        self.layers = []
        
        if conv_configs is not None and fc_configs is not None:
            self._build_model()
    
    def _build_model(self):
        for i, config in enumerate(self.conv_configs):
            conv = conv2D(
                in_channels=config['in_channels'],
                out_channels=config['out_channels'],
                kernel_size=config['kernel_size'],
                stride=config.get('stride', 1),
                padding=config.get('padding', 0)
            )
            if i < len(self.conv_lambda_list):
                conv.weight_decay = True
                conv.weight_decay_lambda = self.conv_lambda_list[i]
            self.layers.append(conv)
            if self.act_func == 'Logistic':
                raise NotImplementedError("Logistic activation not implemented")
            elif self.act_func == 'ReLU':
                relu = ReLU()
                self.layers.append(relu)

        flatten = Flatten()
        self.layers.append(flatten)
        
        for i, config in enumerate(self.fc_configs):
            fc = Linear(
                in_dim=config['in_dim'],
                out_dim=config['out_dim']
            )
            if i < len(self.fc_lambda_list):
                fc.weight_decay = True
                fc.weight_decay_lambda = self.fc_lambda_list[i]
            self.layers.append(fc)
            if i < len(self.fc_configs) - 1:
                if self.act_func == 'Logistic':
                    raise NotImplementedError
                elif self.act_func == 'ReLU':
                    relu = ReLU()
                    self.layers.append(relu)
    
    def __call__(self, X):
        return self.forward(X)
    
    def forward(self, X):
        assert self.conv_configs is not None and self.fc_configs is not None, \
            'Model has not been initialized yet. Use load_model() or create model with configs.'
        
        output = X
        for layer in self.layers:
            output = layer(output)
        return output
    
    def backward(self, loss_grad):
        grad = loss_grad
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad
    
    def load_model(self, param_list):
        with open(param_list, 'rb') as f:
            data = pickle.load(f)
        
        self.conv_configs = data[0]
        self.fc_configs = data[1]
        self.act_func = data[2]
        self.conv_lambda_list = data[3]
        self.fc_lambda_list = data[4]
        conv_params_dict = data[5]
        fc_params_dict = data[6]
        
        self._build_model()
        
        conv_idx = 0
        layer_idx = 0
        for i, layer in enumerate(self.layers):
            if hasattr(layer, 'W') and hasattr(layer, 'b') and layer_idx < len(conv_params_dict['conv']):
                params = conv_params_dict['conv'][layer_idx]
                layer.W = params['W']
                layer.b = params['b']
                layer.params['W'] = layer.W
                layer.params['b'] = layer.b
                if 'weight_decay' in params:
                    layer.weight_decay = params['weight_decay']
                if 'lambda' in params:
                    layer.weight_decay_lambda = params['lambda']
                layer_idx += 1
                conv_idx += 1

        fc_idx = 0
        for i, layer in enumerate(self.layers):
            if hasattr(layer, 'W') and hasattr(layer, 'b') and fc_idx < len(fc_params_dict['fc']):
                if hasattr(layer, 'kernel_size'):
                    continue
                params = fc_params_dict['fc'][fc_idx]
                layer.W = params['W']
                layer.b = params['b']
                layer.params['W'] = layer.W
                layer.params['b'] = layer.b
                if 'weight_decay' in params:
                    layer.weight_decay = params['weight_decay']
                if 'lambda' in params:
                    layer.weight_decay_lambda = params['lambda']
                fc_idx += 1
    
    def save_model(self, save_path):
        conv_params = []
        fc_params = []
        
        for layer in self.layers:
            if hasattr(layer, 'optimizable') and layer.optimizable:
                param_dict = {
                    'W': layer.params['W'].copy() if hasattr(layer.params['W'], 'copy') else layer.params['W'],
                    'b': layer.params['b'].copy() if hasattr(layer.params['b'], 'copy') else layer.params['b'],
                    'weight_decay': getattr(layer, 'weight_decay', False),
                    'lambda': getattr(layer, 'weight_decay_lambda', 0.0)
                }
                
                if hasattr(layer, 'kernel_size'):
                    conv_params.append(param_dict)
                elif hasattr(layer, 'in_dim'):
                    fc_params.append(param_dict)
        
        param_list = [
            self.conv_configs,
            self.fc_configs,
            self.act_func,
            self.conv_lambda_list,
            self.fc_lambda_list,
            {'conv': conv_params},
            {'fc': fc_params}
        ]
        
        with open(save_path, 'wb') as f:
            pickle.dump(param_list, f)
