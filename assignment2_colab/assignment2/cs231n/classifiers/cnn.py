from builtins import object
import numpy as np

from ..layers import *
from ..fast_layers import *
from ..layer_utils import *


class ThreeLayerConvNet(object):
    """
    A three-layer convolutional network with the following architecture:

    conv - relu - 2x2 max pool - affine - relu - affine - softmax

    The network operates on minibatches of data that have shape (N, C, H, W)
    consisting of N images, each with height H and width W and with C input
    channels.
    """

    def __init__(
        self,
        input_dim=(3, 32, 32),
        num_filters=32,
        filter_size=7,
        hidden_dim=100,
        num_classes=10,
        weight_scale=1e-3,
        reg=0.0,
        dtype=np.float32,
    ):
        """
        Initialize a new network.

        Inputs:
        - input_dim: Tuple (C, H, W) giving size of input data
        - num_filters: Number of filters to use in the convolutional layer
        - filter_size: Width/height of filters to use in the convolutional layer
        - hidden_dim: Number of units to use in the fully-connected hidden layer
        - num_classes: Number of scores to produce from the final affine layer.
        - weight_scale: Scalar giving standard deviation for random initialization
          of weights.
        - reg: Scalar giving L2 regularization strength
        - dtype: numpy datatype to use for computation.
        """
        self.params = {}
        self.reg = reg
        self.dtype = dtype
        # 实现一个三层卷积网络，结构为 conv - relu - max pool - affine - relu - affine - softmax
        # 具体实现过程与作业一的两层神经网络类似，需要注意权重矩阵的形状：
        ############################################################################
        # TODO: Initialize weights and biases for the three-layer convolutional    #
        # network. Weights should be initialized from a Gaussian centered at 0.0   #
        # with standard deviation equal to weight_scale; biases should be          #
        # initialized to zero. All weights and biases should be stored in the      #
        #  dictionary self.params. Store weights and biases for the convolutional  #
        # layer using the keys 'W1' and 'b1'; use keys 'W2' and 'b2' for the       #
        # weights and biases of the hidden affine layer, and keys 'W3' and 'b3'    #
        # for the weights and biases of the output affine layer.                   #
        #                                                                          #
        # IMPORTANT: For this assignment, you can assume that the padding          #
        # and stride of the first convolutional layer are chosen so that           #
        # **the width and height of the input are preserved**. Take a look at      #
        # the start of the loss() function to see how that happens.                #
        ############################################################################
        C, H, W = input_dim
        
        #conv
        self.params['W1'] = np.random.normal(0,weight_scale,(num_filters,C,filter_size,filter_size)) 
        # (F,C,HH,WW)
        # 后面括号里是标准的PyTorch/TensorFlow/NumPy中卷积核（filter）的维度排列。
        # num_filters：你要用多少个卷积核（即输出通道数）。
        # C：输入图像的通道数
        # 每个滤波器跨越所有输入通道，所以第二个维度是 C
        # filter_size × filter_size：每个卷积核的空间尺寸（假设是正方形）。
        # np.random.normal(0, weight_scale, ...)是高斯（正态）分布初始化
        # 均值为 0，标准差为 weight_scale
        self.params['b1'] = np.zeros(num_filters)

        # W1 是卷积层的权重，所以形状是四维 (F, C, HH, WW)：
        # 过滤器个数 F、输入通道 C、核高 HH、核宽 WW。卷积核本身有空间大小（HH×WW），所以需要四个维度。

        # W2 是全连接（affine）层的权重，所以形状是二维 (fan_in, fan_out)：
        # 全连接层做的是“向量 × 矩阵”，没有空间维度的卷积核概念，因此只需要输入维度和输出维度两项。
        # 偏置向量的长度总等于“该层的输出个数”。
        # 卷积层的“输出个数”是滤波器数 num_filters，所以 b1 用 num_filters；
        # 全连接隐藏层的“输出个数”是 hidden_dim，所以 b2 用 hidden_dim。
        # 而 W2 前面的 num_filters 是上一层展平后的输入维度里的一部分。
        self.params['W2'] = np.random.normal(0,weight_scale,(num_filters*H*W//4,hidden_dim))
        # hidden affine layer
        self.params['b2'] = np.zeros(hidden_dim)
        # 这层是 affine → ReLU 里的affine。
        # 权重形状 (fan_in, fan_out)：
        # fan_in = num_filters * H * W // 4
        #为啥是 // 4？因为前面用了 2×2 最大池化、stride=2，把空间尺寸各缩一半：
        # H → H/2、W → W/2
        # fan_out = hidden_dim（隐藏单元个数）。
        # 偏置形状 (hidden_dim,)：每个隐藏神经元一个偏置。
        
        # 卷积核：(F, C, HH, WW)，偏置 (F,)。
        # 全连接：W=(fan_in, fan_out), b=(fan_out,)。
        # 上一层的输出维度 = 下一层的 fan_in

        self.params['W3'] = np.random.normal(0,weight_scale,(hidden_dim,num_classes))
        self.params['b3'] = np.zeros(num_classes)
        # output affine layer

        # 卷积层（conv）
        # 权重 W1 形状：(F, C, HH, WW)
        # F = num_filters（这层输出通道数 = 滤波器个数）
        # C（输入通道数，比如 RGB=3）
        # HH = WW = filter_size（核的高和宽）
        # 偏置 b1 形状：(F,) = (num_filters,)（每个滤波器一个偏置）
        
        # 第一层全连接（affine → ReLU）
        # 卷积后做 2×2、stride=2 的池化，空间尺寸减半：H → H/2，W → W/2。展平后作为全连接输入。
        # fan_in（这一层的输入长度）
        # fan_in = num_filters * (H/2) * (W/2) = num_filters * H * W // 4
        # fan_out（这一层的输出单元数）
        # fan_out = hidden_dim
        # 权重 W2 形状：(fan_in, fan_out) = (num_filters*H*W//4, hidden_dim)
        # 偏置 b2 形状：(fan_out,) = (hidden_dim,)

        # 最后一层全连接（affine → softmax）
        # fan_in = hidden_dim
        # fan_out = num_classes
        # 权重 W3 形状：(hidden_dim, num_classes)
        # 偏置 b3 形状：(num_classes,)

        ############################################################################
        #                             END OF YOUR CODE                             #
        ############################################################################

        for k, v in self.params.items():
            self.params[k] = v.astype(dtype)

    def loss(self, X, y=None):
        """
        Evaluate loss and gradient for the three-layer convolutional network.

        Input / output: Same API as TwoLayerNet in fc_net.py.
        """
        W1, b1 = self.params["W1"], self.params["b1"]
        W2, b2 = self.params["W2"], self.params["b2"]
        W3, b3 = self.params["W3"], self.params["b3"]

        # pass conv_param to the forward pass for the convolutional layer
        # Padding and stride chosen to preserve the input spatial size
        filter_size = W1.shape[2]
        conv_param = {"stride": 1, "pad": (filter_size - 1) // 2}

        # pass pool_param to the forward pass for the max-pooling layer
        pool_param = {"pool_height": 2, "pool_width": 2, "stride": 2}

        scores = None
        ############################################################################
        # TODO: Implement the forward pass for the three-layer convolutional net,  #
        # computing the class scores for X and storing them in the scores          #
        # variable.                                                                #
        #                                                                          #
        # Remember you can use the functions defined in cs231n/fast_layers.py and  #
        # cs231n/layer_utils.py in your implementation (already imported).         #
        ############################################################################
        # conv - relu - max pool - affine - relu - affine - softmax
        # 以下这些函数会返回 (out, cache)，得存cache
        out1,cache1 = conv_relu_pool_forward(X,W1,b1,conv_param,pool_param)
        out2,cache2 = affine_relu_forward(out1,W2,b2)
        scores, cache3 = affine_forward(out2,W3,b3)



        ############################################################################
        #                             END OF YOUR CODE                             #
        ############################################################################

        if y is None:
            return scores

        loss, grads = 0, {}
        ############################################################################
        # TODO: Implement the backward pass for the three-layer convolutional net, #
        # storing the loss and gradients in the loss and grads variables. Compute  #
        # data loss using softmax, and make sure that grads[k] holds the gradients #
        # for self.params[k]. Don't forget to add L2 regularization!               #
        #                                                                          #
        # NOTE: To ensure that your implementation matches ours and you pass the   #
        # automated tests, make sure that your L2 regularization includes a factor #
        # of 0.5 to simplify the expression for the gradient.                      #
        ############################################################################
        #以下debug一直没发现问题，由AI修正
        # ----- loss 与 softmax 梯度（顺序别反了！）
        data_loss, dscores = softmax_loss(scores, y)
        reg_loss = 0.5 * self.reg * (np.sum(W1*W1) + np.sum(W2*W2) + np.sum(W3*W3))
        loss = data_loss + reg_loss

        # ----- 反向传播（注意把 cache 传回去）
        dx3, dW3, db3 = affine_backward(dscores, cache3)
        dx2, dW2, db2 = affine_relu_backward(dx3, cache2)
        dx1, dW1, db1 = conv_relu_pool_backward(dx2, cache1)

        # ----- 加上 L2 正则的梯度
        dW3 += self.reg * W3
        dW2 += self.reg * W2
        dW1 += self.reg * W1

        # ----- 打包
        grads = {
            'W1': dW1, 'b1': db1,
            'W2': dW2, 'b2': db2,
            'W3': dW3, 'b3': db3,
        }

        ############################################################################
        #                             END OF YOUR CODE                             #
        ############################################################################

        return loss, grads
