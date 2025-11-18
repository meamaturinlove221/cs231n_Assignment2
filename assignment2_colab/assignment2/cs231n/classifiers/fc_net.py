from builtins import range
from builtins import object
import numpy as np

from ..layers import *
from ..layer_utils import *


class FullyConnectedNet(object):
    """Class for a multi-layer fully connected neural network.

    Network contains an arbitrary number of hidden layers, ReLU nonlinearities,
    and a softmax loss function. This will also implement dropout and batch/layer
    normalization as options. For a network with L layers, the architecture will be

    {affine - [batch/layer norm] - relu - [dropout]} x (L - 1) - affine - softmax

    where batch/layer normalization and dropout are optional and the {...} block is
    repeated L - 1 times.

    Learnable parameters are stored in the self.params dictionary and will be learned
    using the Solver class.
    """

    def __init__(
        self,
        hidden_dims,
        input_dim=3 * 32 * 32,
        num_classes=10,
        dropout_keep_ratio=1,
        normalization=None,
        reg=0.0,
        weight_scale=1e-2,
        dtype=np.float32,
        seed=None,
    ):
        """Initialize a new FullyConnectedNet.

        Inputs:
        - hidden_dims: A list of integers giving the size of each hidden layer.
        - input_dim: An integer giving the size of the input.
        - num_classes: An integer giving the number of classes to classify.
        - dropout_keep_ratio: Scalar between 0 and 1 giving dropout strength.
            If dropout_keep_ratio=1 then the network should not use dropout at all.
        - normalization: What type of normalization the network should use. Valid values
            are "batchnorm", "layernorm", or None for no normalization (the default).
        - reg: Scalar giving L2 regularization strength.
        - weight_scale: Scalar giving the standard deviation for random
            initialization of the weights.
        - dtype: A numpy datatype object; all computations will be performed using
            this datatype. float32 is faster but less accurate, so you should use
            float64 for numeric gradient checking.
        - seed: If not None, then pass this random seed to the dropout layers.
            This will make the dropout layers deteriminstic so we can gradient check the model.
        """
        self.normalization = normalization
        self.use_dropout = dropout_keep_ratio != 1
        self.reg = reg
        self.num_layers = 1 + len(hidden_dims)
        self.dtype = dtype
        self.params = {}

        ############################################################################
        # TODO: Initialize the parameters of the network, storing all values in    #
        # the self.params dictionary. Store weights and biases for the first layer #
        # in W1 and b1; for the second layer use W2 and b2, etc. Weights should be #
        # initialized from a normal distribution centered at 0 with standard       #
        # deviation equal to weight_scale. Biases should be initialized to zero.   #
        #                                                                          #
        # When using batch normalization, store scale and shift parameters for the #
        # first layer in gamma1 and beta1; for the second layer use gamma2 and     #
        # beta2, etc. Scale parameters should be initialized to ones and shift     #
        # parameters should be initialized to zeros.                               #
        ############################################################################
        
        #初始化权重与偏置
        dims = [input_dim] + hidden_dims + [num_classes]
        for i in range(1, len(dims)):
            self.params[f'W{i}'] = (weight_scale * np.random.randn(dims[i-1], dims[i])).astype(dtype)
            self.params[f'b{i}'] = np.zeros(dims[i], dtype=dtype)
        self.bn_params = []  # 先给一个缺省值，确保属性存在
        if self.normalization == "batchnorm":
            # 为每个“隐藏层”（1..L-1）初始化一对 gamma/beta；最后一层不做 BN
            for i in range(1, self.num_layers):
                self.params[f'gamma{i}'] = np.ones(dims[i], dtype=dtype)
                self.params[f'beta{i}']  = np.zeros(dims[i], dtype=dtype)
            # 每个 BN 层一个 bn_param，用于保存 running 统计 & mode
            self.bn_params = [{"mode": "train"} for _ in range(self.num_layers - 1)]
        elif self.normalization == "layernorm":
            # 本作业后面会用到；这里先占位
            self.bn_params = [{} for _ in range(self.num_layers - 1)]
        # 否则：保持 bn_params = []
        ############################################################################
        #                             END OF YOUR CODE                             #
        ############################################################################

        # When using dropout we need to pass a dropout_param dictionary to each
        # dropout layer so that the layer knows the dropout probability and the mode
        # (train / test). You can pass the same dropout_param to each dropout layer.
        self.dropout_param = {}
        if self.use_dropout:
            self.dropout_param = {"mode": "train", "p": dropout_keep_ratio}
            if seed is not None:
                self.dropout_param["seed"] = seed

        # With batch normalization we need to keep track of running means and
        # variances, so we need to pass a special bn_param object to each batch
        # normalization layer. You should pass self.bn_params[0] to the forward pass
        # of the first batch normalization layer, self.bn_params[1] to the forward
        # pass of the second batch normalization layer, etc.
        self.bn_params = []
        if self.normalization == "batchnorm":
            self.bn_params = [{"mode": "train"} for i in range(self.num_layers - 1)]
        if self.normalization == "layernorm":
            self.bn_params = [{} for i in range(self.num_layers - 1)]

        # Cast all parameters to the correct datatype.
        for k, v in self.params.items():
            self.params[k] = v.astype(dtype)

    def loss(self, X, y=None):
        """Compute loss and gradient for the fully connected net.
        
        Inputs:
        - X: Array of input data of shape (N, d_1, ..., d_k)
        - y: Array of labels, of shape (N,). y[i] gives the label for X[i].

        Returns:
        If y is None, then run a test-time forward pass of the model and return:
        - scores: Array of shape (N, C) giving classification scores, where
            scores[i, c] is the classification score for X[i] and class c.

        If y is not None, then run a training-time forward and backward pass and
        return a tuple of:
        - loss: Scalar value giving the loss
        - grads: Dictionary with the same keys as self.params, mapping parameter
            names to gradients of the loss with respect to those parameters.
        """
        X = X.astype(self.dtype)
        mode = "test" if y is None else "train"

        # Set train/test mode for batchnorm params and dropout param since they
        # behave differently during training and testing.
        if self.use_dropout:
            self.dropout_param["mode"] = mode
        if self.normalization == "batchnorm":
            for bn_param in self.bn_params:
                bn_param["mode"] = mode
        scores = None
        ############################################################################
        # TODO: Implement the forward pass for the fully connected net, computing  #
        # the class scores for X and storing them in the scores variable.          #
        #                                                                          #
        # When using dropout, you'll need to pass self.dropout_param to each       #
        # dropout forward pass.                                                    #
        #                                                                          #
        # When using batch normalization, you'll need to pass self.bn_params[0] to #
        # the forward pass for the first batch normalization layer, pass           #
        # self.bn_params[1] to the forward pass for the second batch normalization #
        # layer, etc.                                                              #
        ############################################################################

        # BatchNorm（BN）：按 batch 维（axis=0）统计均值/方差；对每个特征维独立标准化。训练和测试公式不同，需要 running_mean/var。

        # LayerNorm（LN）：按 特征维（axis=1）统计均值/方差；对每个样本独立标准化。训练和测试公式相同，不需要 running 统计。

        # 这意味着：把 BN 中所有“对 axis=0 的聚合”（比如 np.mean(x, axis=0)）替换为“对 axis=1 的聚合”，你基本就得到 LN 了。

        #前向：把class scores存入scores变量
        out = X # 增设输入
        cache = [] # 每层存 (fc_cache, relu_cache, dropout_cache) 

        # 隐藏层：Affine -> ReLU -> (Dropout)
        for i in range(1, self.num_layers):
            Wi = self.params[f'W{i}']
            bi = self.params[f'b{i}']
            out, fc_cache = affine_forward(out, Wi, bi)

            bn_cache = None
            if self.normalization == "batchnorm":
                gamma, beta = self.params[f'gamma{i}'], self.params[f'beta{i}']
                out, bn_cache = batchnorm_forward(out, gamma, beta, self.bn_params[i-1])

            out, relu_cache = relu_forward(out)

            do_cache = None
            if self.use_dropout:
                out, do_cache = dropout_forward(out, self.dropout_param)
            
            cache.append((fc_cache,bn_cache,relu_cache,do_cache))
        
        # caches里每层都放四元组，即使没开BN/Dropout也放None，这样反向时统一解包不出错。
        # 最后一层不做BN/激活，只做一次affine_forward，并保存final_cache，反向要用。
        
        # 最后一层：Affine -> scores（不做 ReLU/BN）
        W_last = self.params[f'W{self.num_layers}']
        b_last = self.params[f'b{self.num_layers}']
        #原写法 scores= affine_forward(X, W_last, b_last)是错误的
        #affine_forward 会返回 (out, cache) 两个值，这里必须解包：
        scores, final_cache = affine_forward(out, W_last, b_last)
        ############################################################################
        #                             END OF YOUR CODE                             #
        ############################################################################

        # If test mode return early.
        if mode == "test":
            return scores

        loss, grads = 0.0, {}
        ############################################################################
        # TODO: Implement the backward pass for the fully connected net. Store the #
        # loss in the loss variable and gradients in the grads dictionary. Compute #
        # data loss using softmax, and make sure that grads[k] holds the gradients #
        # for self.params[k]. Don't forget to add L2 regularization!               #
        #                                                                          #
        # When using batch/layer normalization, you don't need to regularize the   #
        # scale and shift parameters.                                              #
        #                                                                          #
        # NOTE: To ensure that your implementation matches ours and you pass the   #
        # automated tests, make sure that your L2 regularization includes a factor #
        # of 0.5 to simplify the expression for the gradient.                      #
        ############################################################################
        # === 反向：softmax 损失 + 梯度；别忘了 0.5*reg*||W||^2 的 L2 正则 ===
        loss, dscores = softmax_loss(scores, y)

        # L2 正则加到 loss（只对 W）
        for i in range(1, self.num_layers + 1):
            W = self.params[f'W{i}']
            loss += 0.5 * self.reg * np.sum(W * W)

        grads = {}

        # (1) 先对“最后一层”做 affine_backward，拿到反传起点 dx
        dx, dW, db = affine_backward(dscores, final_cache)
        grads[f'W{self.num_layers}'] = dW + self.reg * self.params[f'W{self.num_layers}']
        grads[f'b{self.num_layers}'] = db

        # (2) 再把隐藏层按相反顺序回放：Dropout^T -> ReLU^T -> (BN^T) -> Affine^T
        for i in reversed(range(1, self.num_layers)):
            fc_cache, bn_cache, relu_cache, do_cache = cache[i-1]

            if self.use_dropout:
                dx = dropout_backward(dx, do_cache)

            dx = relu_backward(dx, relu_cache)

            if self.normalization == "batchnorm":
                dx, dgamma, dbeta = batchnorm_backward_alt(dx, bn_cache)
                grads[f'gamma{i}'] = dgamma
                grads[f'beta{i}']  = dbeta

            dx, dW, db = affine_backward(dx, fc_cache)
            grads[f'W{i}'] = dW + self.reg * self.params[f'W{i}']
            grads[f'b{i}'] = db
        ############################################################################
        #                             END OF YOUR CODE                             #
        ############################################################################

        return loss, grads
