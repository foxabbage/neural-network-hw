from abc import abstractmethod
import numpy as np
from numba import njit

class Layer():
    def __init__(self) -> None:
        self.optimizable = True
    
    def forward(self, X):
        pass

    def backward(self, grads):
        pass


class Linear(Layer):
    """
    The linear layer for a neural network. You need to implement the forward function and the backward function.
    """
    def __init__(self, in_dim, out_dim, initialize_method="he", weight_decay=False, weight_decay_lambda=1e-8) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        if initialize_method == "he":
            std = np.sqrt(2.0/in_dim)
            self.W = np.random.normal(0, std, (in_dim, out_dim))
            self.b = np.ones((1, out_dim))*0.01
        self.grads = {'W' : None, 'b' : None}
        self.input = None # Record the input for backward process.

        self.params = {'W' : self.W, 'b' : self.b}

        self.weight_decay = weight_decay # whether using weight decay
        self.weight_decay_lambda = weight_decay_lambda # control the intensity of weight decay
            
    
    def __call__(self, X) -> np.ndarray:
        return self.forward(X)

    def forward(self, X):
        """
        input: [batch_size, in_dim]
        out: [batch_size, out_dim]
        """
        self.input = X
        return X@self.params["W"] + self.params["b"]

    def backward(self, grad : np.ndarray):
        """
        input: [batch_size, out_dim] the grad passed by the next layer.
        output: [batch_size, in_dim] the grad to be passed to the previous layer.
        This function also calculates the grads for W and b.
        """
        self.grads["W"] = self.input.T@grad
        self.grads["b"] = np.sum(grad, axis=0, keepdims=True)
        return grad@self.params["W"].T
    
    def clear_grad(self):
        self.grads = {'W' : None, 'b' : None}

class conv2D(Layer):
    """
    The 2D convolutional layer. Try to implement it on your own.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, initialize_method="he", weight_decay=False, weight_decay_lambda=1e-8) -> None:
        super().__init__()
        assert kernel_size>=stride
        assert kernel_size>padding
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        if initialize_method == "he":
            std = np.sqrt(2.0/in_channels)
            self.W = np.random.normal(0, std, (out_channels, in_channels, kernel_size, kernel_size))
            self.b = np.ones((1, out_channels))*0.01
        self.grads = {'W' : None, 'b' : None}
        self.input = None # Record the input for backward process.

        self.params = {'W' : self.W, 'b' : self.b}

        self.weight_decay = weight_decay # whether using weight decay
        self.weight_decay_lambda = weight_decay_lambda # control the intensity of weight decay

    def __call__(self, X) -> np.ndarray:
        return self.forward(X)
    
    def forward(self, X):
        """
        input X: [batch, channels, H, W]
        W : [1, out, in, k, k]
        no padding
        """
        batch, channels, H, W = X.shape
        assert channels == self.in_channels
        self.input = X
        H_out = (H+2*self.padding-self.kernel_size)//self.stride + 1
        assert (H+2*self.padding-self.kernel_size)%self.stride <= self.padding, "information lost"
        W_out = (W+2*self.padding-self.kernel_size)//self.stride + 1
        assert (W+2*self.padding-self.kernel_size)%self.stride <= self.padding, "information lost"
        X_output = np.zeros((batch, self.out_channels, H_out, W_out))
        X_padded = np.pad(X, ((0,0),(0,0),(self.padding,self.padding),(self.padding,self.padding)))
        cnn_forward(X_output, X_padded, self.params["W"], self.params["b"], self.stride, self.kernel_size)
        return X_output

    def backward(self, grads):
        """
        grads : [batch_size, out_channel, new_H, new_W]
        """
        batch, out_channels, new_H, new_W = grads.shape
        batch0, _, H, W = self.input.shape
        assert out_channels == self.out_channels
        assert batch == batch0
        dW = np.zeros_like(self.params["W"])
        a = (H-self.kernel_size+2*self.padding)%self.stride
        b = (W-self.kernel_size+2*self.padding)%self.stride
        input_padded = np.pad(self.input, ((0,0),(0,0),(self.padding,self.padding-a),(self.padding,self.padding-b)))
        dw_backward(dW, input_padded, grads, out_channels, self.in_channels, self.kernel_size, self.stride, new_H, new_W)
        self.grads["W"] = dW
        self.grads["b"] = np.sum(grads, axis=(0, 2, 3), keepdims=False).reshape((self.params["b"].shape[0], self.params["b"].shape[1]))
        dX = np.zeros_like(self.input)
        dX_backward(dX, self.params["W"], grads, batch, self.in_channels, self.out_channels, H, W, self.kernel_size, self.padding, self.stride, new_H, new_W)
        return dX

    
    def clear_grad(self):
        self.grads = {'W' : None, 'b' : None}
        
class ReLU(Layer):
    """
    An activation layer with optional dropout.
    """
    def __init__(self, dropout_rate: float = 0.1, dropout = False) -> None:
        super().__init__()
        self.input = None
        self.dropout_rate = dropout_rate
        self.mask = None
        self.optimizable = False
        self.dropout = dropout

    def __call__(self, X, dropout=False):
        return self.forward(X, dropout)

    def forward(self, X, dropout=False):
        flag = dropout and self.dropout
        self.input = X
        output = np.where(X < 0, 0, X)
        if flag and self.dropout_rate > 0:
            keep_prob = 1 - self.dropout_rate
            self.mask = (np.random.random(X.shape) < keep_prob).astype(float)
            output = output * self.mask / keep_prob
        return output
    
    def backward(self, grads):
        assert self.input.shape == grads.shape
        dout = np.where(self.input < 0, 0, grads)
        if self.dropout and self.dropout_rate > 0 and self.mask is not None:
            keep_prob = 1 - self.dropout_rate
            dout = dout * self.mask / keep_prob
        return dout
    
class MultiCrossEntropyLoss(Layer):
    """
    A multi-cross-entropy loss layer, with Softmax layer in it, which could be cancelled by method cancel_softmax
    """
    def __init__(self, model = None, max_classes = 10) -> None:
        super().__init__()
        self.optimizable = False
        self.model = model
        self.input = None
        self.max_classes = max_classes
        self.has_softmax = True

    def __call__(self, predicts, labels):
        return self.forward(predicts, labels)
    
    def forward(self, predicts, labels):
        """
        predicts: [batch_size, D]
        labels : [batch_size, ]
        This function generates the loss.
        """
        assert predicts.shape[1] == self.max_classes
        if self.has_softmax:
            exp_x = np.exp(predicts - np.max(predicts, axis=1, keepdims=True))
            predicts = exp_x / np.sum(exp_x, axis=1, keepdims=True)
        batch_size = predicts.shape[0]
        correct_probs = predicts[np.arange(batch_size), labels.astype(int)]
        correct_probs = np.clip(correct_probs, 1e-12, 1.0)
        loss = -np.mean(np.log(correct_probs))
        self.input = (predicts, labels)
        return loss
    
    def backward(self):
        predicts, labels = self.input
        batch_size = predicts.shape[0]
        if self.has_softmax:
            one_hot = np.zeros_like(predicts)
            one_hot[np.arange(batch_size), labels.astype(int)] = 1.0
            self.grads = (predicts - one_hot) / batch_size
        else:
            one_hot = np.zeros_like(predicts)
            one_hot[np.arange(batch_size), labels.astype(int)] = 1.0
            self.grads = -(one_hot / (predicts + 1e-12)) / batch_size
        self.model.backward(self.grads)

    def cancel_soft_max(self):
        self.has_softmax = False
        return self

class Flatten(Layer):
    """
    flatten a CNN layer to MLP
    """
    def __init__(self) -> None:
        super().__init__()
        self.input_shape = None
        self.optimizable = False

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        self.input_shape = X.shape
        batch_size = X.shape[0]
        return X.reshape(batch_size, -1)

    def backward(self, grads):
        return grads.reshape(self.input_shape)

class L2Regularization(Layer):
    """
    L2 Reg can act as weight decay that can be implemented in class Linear.
    """
    pass
       
def softmax(X):
    x_max = np.max(X, axis=1, keepdims=True)
    x_exp = np.exp(X - x_max)
    partition = np.sum(x_exp, axis=1, keepdims=True)
    return x_exp / partition

@njit
def cnn_forward(X_output:np.ndarray, X_padded:np.ndarray, W:np.ndarray, b:np.ndarray, stride:int, kernel_size:int):
    batch, out_channels, H_out, W_out = X_output.shape
    for i1 in range(batch):
        X_batch = X_padded[i1]
        for i2 in range(out_channels):
            for i3 in range(H_out):
                for i4 in range(W_out):
                    X_output[i1, i2, i3, i4] = np.sum(W[i2]*X_batch[:, stride*i3:stride*i3+kernel_size, stride*i4:stride*i4+kernel_size]) + b[0, i2]

@njit
def dw_backward(dW:np.ndarray, input_padded:np.ndarray, grads:np.ndarray, oc:int, ic:int, k:int, s:int, new_H:int, new_W:int):
    for i1 in range(oc):
        for i2 in range(ic):
            for i3 in range(k):
                for i4 in range(k):
                    dW[i1, i2, i3, i4] = np.sum(grads[:, i1]*input_padded[:, i2, i3:i3+new_H*s:s, i4:i4+new_W*s:s])

@njit
def dX_backward(dX:np.ndarray, W_para:np.ndarray, grads:np.ndarray, batch:int, ic:int, oc:int, H:int, W:int, k:int, p:int, s:int, new_H:int, new_W:int):
    for i1 in range(batch):
        for i2 in range(ic):
            X_batch = np.zeros((oc, H+k-1, W+k-1))
            X_batch[:, k-1-p:k-1-p+new_H*s:s, k-1-p:k-1-p+new_W*s:s] = grads[i1]
            for i3 in range(H):
                for i4 in range(W):
                    dX[i1, i2, i3, i4] = np.sum(X_batch[:, i3:i3+k, i4:i4+k]*W_para[:, i2, ::-1, ::-1])