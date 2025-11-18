from builtins import range
import numpy as np


def affine_forward(x, w, b):
    """Computes the forward pass for an affine (fully connected) layer.

    The input x has shape (N, d_1, ..., d_k) and contains a minibatch of N
    examples, where each example x[i] has shape (d_1, ..., d_k). We will
    reshape each input into a vector of dimension D = d_1 * ... * d_k, and
    then transform it to an output vector of dimension M.

    Inputs:
    - x: A numpy array containing input data, of shape (N, d_1, ..., d_k)
    - w: A numpy array of weights, of shape (D, M)
    - b: A numpy array of biases, of shape (M,)

    Returns a tuple of:
    - out: output, of shape (N, M)
    - cache: (x, w, b)
    """
    """
    前向：把输入张量 x 展平成二维，再做一次线性变换
    输入:
      x: (N, d1, ..., dk)
      w: (D, M)  其中 D = d1*...*dk
      b: (M,)
    输出:
      out: (N, M)
      cache: 反向需要的中间量
    """
    out = None
    ###########################################################################
    # TODO: Copy over your solution from Assignment 1.                        #
    ###########################################################################
    N = x.shape[0]
    X2 = x.reshape(N, -1)  # 把每个样本拉平成长度D的向量
    # 第一维保持 N，剩下所有维度合并成一维，长度我不算了，你帮我自动算（-1）。
    # -1在reshape里是“自适应”占位符：只能出现一次，由 NumPy 依据元素总数自动推出来。
    # reshape:在不改动底层数据（多数情况下）的前提下，改变张量的形状。
    out = X2.dot(w)+b
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    cache = (x, w, b)
    return out, cache


def affine_backward(dout, cache):
    """Computes the backward pass for an affine (fully connected) layer.

    Inputs:
    - dout: Upstream derivative, of shape (N, M)
    - cache: Tuple of:
      - x: Input data, of shape (N, d_1, ... d_k)
      - w: Weights, of shape (D, M)
      - b: Biases, of shape (M,)

    Returns a tuple of:
    - dx: Gradient with respect to x, of shape (N, d1, ..., d_k)
    - dw: Gradient with respect to w, of shape (D, M)
    - db: Gradient with respect to b, of shape (M,)
    """
    """
    反向：对 Y=XW+b 求梯度
      dout: (N,M) 上游梯度
    返回:
      dx: 与 x 同形状
      dw: (D,M)
      db: (M,)
    """
    x, w, b = cache
    dx, dw, db = None, None, None
    ###########################################################################
    # TODO: Copy over your solution from Assignment 1.                        #
    ###########################################################################
    N = x.shape[0]
    X2 = x.reshape(N,-1) # (N,D)

    dX2 = dout.dot(w.T)
    dw = X2.T.dot(dout)
    db = np.sum(dout,axis=0)

    # 前向把 (N, C, H, W) 压成了 (N, D)；
    # 反向拿到 dX2 的梯度形状是 (N, D)，必须还原成输入的原始形状，才能把梯度传给上一层。
    # 用dX2.reshape(x.shape)就等价于：“把它改回前向时x的原形状”。

    dx = dX2.reshape(x.shape) # 还原形状
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx, dw, db


def relu_forward(x):
    """Computes the forward pass for a layer of rectified linear units (ReLUs).

    Input:
    - x: Inputs, of any shape

    Returns a tuple of:
    - out: Output, of the same shape as x
    - cache: x
    """
    """
    前向：ReLU(x)=max(0,x) 逐元素
    """
    out = None
    ###########################################################################
    # TODO: Copy over your solution from Assignment 1.                        #
    ###########################################################################
    out = np.maximum(0,x)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    cache = x
    return out, cache


def relu_backward(dout, cache):
    """Computes the backward pass for a layer of rectified linear units (ReLUs).

    Input:
    - dout: Upstream derivatives, of any shape
    - cache: Input x, of same shape as dout

    Returns:
    - dx: Gradient with respect to x
    """
    """
    反向：梯度只在 x>0 处通过
    """
    dx, x = None, cache
    ###########################################################################
    # TODO: Copy over your solution from Assignment 1.                        #
    ###########################################################################
    x = cache
    dx = dout * (x > 0)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx


def softmax_loss(x, y):
    """Computes the loss and gradient for softmax classification.

    Inputs:
    - x: Input data, of shape (N, C) where x[i, j] is the score for the jth
      class for the ith input.
    - y: Vector of labels, of shape (N,) where y[i] is the label for x[i] and
      0 <= y[i] < C

    Returns a tuple of:
    - loss: Scalar giving the loss
    - dx: Gradient of the loss with respect to x
    """
    loss, dx = None, None
    """
    Softmax + 交叉熵损失（数值稳定写法）
    输入:
      x: (N, C) 未归一化的得分
      y: (N,)  每个样本的标签 0..C-1
    返回:
      loss: 标量
      dx: 对 x 的梯度 (N,C)
    """
    ###########################################################################
    # TODO: Copy over your solution from Assignment 1.                        #
    ###########################################################################
    shifted = x - np.max(x, axis=1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / np.sum(exp, axis=1, keepdims=True)   # (N,C)

    N = x.shape[0]
    loss = -np.mean(np.log(probs[np.arange(N), y]))    # 平均交叉熵

    dx = probs
    dx[np.arange(N), y] -= 1
    dx /= N
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return loss, dx


def batchnorm_forward(x, gamma, beta, bn_param):
    """Forward pass for batch normalization.

    During training the sample mean and (uncorrected) sample variance are
    computed from minibatch statistics and used to normalize the incoming data.
    During training we also keep an exponentially decaying running mean of the
    mean and variance of each feature, and these averages are used to normalize
    data at test-time.

    At each timestep we update the running averages for mean and variance using
    an exponential decay based on the momentum parameter:

    running_mean = momentum * running_mean + (1 - momentum) * sample_mean
    running_var = momentum * running_var + (1 - momentum) * sample_var

    Note that the batch normalization paper suggests a different test-time
    behavior: they compute sample mean and variance for each feature using a
    large number of training images rather than using a running average. For
    this implementation we have chosen to use running averages instead since
    they do not require an additional estimation step; the torch7
    implementation of batch normalization also uses running averages.

    Input:
    - x: Data of shape (N, D)
    - gamma: Scale parameter of shape (D,)
    - beta: Shift paremeter of shape (D,)
    - bn_param: Dictionary with the following keys:
      - mode: 'train' or 'test'; required
      - eps: Constant for numeric stability
      - momentum: Constant for running mean / variance.
      - running_mean: Array of shape (D,) giving running mean of features
      - running_var Array of shape (D,) giving running variance of features

    Returns a tuple of:
    - out: of shape (N, D)
    - cache: A tuple of values needed in the backward pass
    """
    mode = bn_param["mode"]
    eps = bn_param.get("eps", 1e-5)
    momentum = bn_param.get("momentum", 0.9)

    N, D = x.shape
    running_mean = bn_param.get("running_mean", np.zeros(D, dtype=x.dtype))
    running_var = bn_param.get("running_var", np.zeros(D, dtype=x.dtype))

    out, cache = None, None
    if mode == "train":
        #######################################################################
        # TODO: Implement the training-time forward pass for batch norm.      #
        # Use minibatch statistics to compute the mean and variance, use      #
        # these statistics to normalize the incoming data, and scale and      #
        # shift the normalized data using gamma and beta.                     #
        #                                                                     #
        # You should store the output in the variable out. Any intermediates  #
        # that you need for the backward pass should be stored in the cache   #
        # variable.                                                           #
        #                                                                     #
        # You should also use your computed sample mean and variance together #
        # with the momentum variable to update the running mean and running   #
        # variance, storing your result in the running_mean and running_var   #
        # variables.                                                          #
        #                                                                     #
        # Note that though you should be keeping track of the running         #
        # variance, you should normalize the data based on the standard       #
        # deviation (square root of variance) instead!                        #
        # Referencing the original paper (https://arxiv.org/abs/1502.03167)   #
        # might prove to be helpful.                                          #
        #######################################################################
        sample_mean = np.mean(x, axis=0)# mean
        sample_var =  np.var(x, axis=0)# variance


        x_normalized = (x - sample_mean) / np.sqrt(sample_var + eps)# normalize the incoming data
        out = gamma * x_normalized + beta#  shift the normalized data using gamma and beta

        running_mean = momentum * running_mean + (1 - momentum) * sample_mean
        running_var = momentum * running_var + (1 - momentum) * sample_var
        
        cache = (x,x_normalized,sample_mean,sample_var+eps,gamma)
        #######################################################################
        #                           END OF YOUR CODE                          #
        #######################################################################
    elif mode == "test":
        #######################################################################
        # TODO: Implement the test-time forward pass for batch normalization. #
        # Use the running mean and variance to normalize the incoming data,   #
        # then scale and shift the normalized data using gamma and beta.      #
        # Store the result in the out variable.                               #
        #######################################################################
        #同前文


        out1 = (x - running_mean) / np.sqrt(running_var + eps)# normalize the incoming data
        out = gamma * out1 + beta#  shift the normalized data using gamma and beta


        #######################################################################
        #                          END OF YOUR CODE                           #
        #######################################################################
    else:
        raise ValueError('Invalid forward batchnorm mode "%s"' % mode)

    # Store the updated running means back into bn_param
    bn_param["running_mean"] = running_mean
    bn_param["running_var"] = running_var

    return out, cache


def batchnorm_backward(dout, cache):
    # 与参考 forward 对齐的 5 元组
    x, x_hat, mean, var_eps, gamma = cache
    import numpy as np
    N, D = x.shape

    invstd = 1.0 / np.sqrt(var_eps)
    xmu = x - mean

    # 仿射部分
    dbeta  = np.sum(dout, axis=0)
    dgamma = np.sum(dout * x_hat, axis=0)
    dx_hat = dout * gamma

    # 链式拆解
    dvar = np.sum(dx_hat * xmu * (-0.5) * (var_eps ** -1.5), axis=0)
    dmu  = np.sum(dx_hat * (-invstd), axis=0) + dvar * np.mean(-2.0 * xmu, axis=0)
    dx   = dx_hat * invstd + dvar * (2.0 / N) * xmu + dmu / N

    return dx, dgamma, dbeta



def batchnorm_backward_alt(dout, cache):
    """Alternative backward pass for batch normalization.

    For this implementation you should work out the derivatives for the batch
    normalizaton backward pass on paper and simplify as much as possible. You
    should be able to derive a simple expression for the backward pass.
    See the jupyter notebook for more hints.

    Note: This implementation should expect to receive the same cache variable
    as batchnorm_backward, but might not use all of the values in the cache.

    Inputs / outputs: Same as batchnorm_backward
    """
    # 以下为AI修订，知乎原文维度不对应
    x, x_hat, mean, var_eps, gamma = cache
    import numpy as np
    N, D = x.shape
    invstd = 1.0 / np.sqrt(var_eps)

    dbeta  = np.sum(dout, axis=0)
    dgamma = np.sum(dout * x_hat, axis=0)

    dx_hat = dout * gamma
    dx = (1.0 / N) * invstd * (
        N * dx_hat
        - np.sum(dx_hat, axis=0)
        - x_hat * np.sum(dx_hat * x_hat, axis=0)
    )


    
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################

    return dx, dgamma, dbeta


def layernorm_forward(x, gamma, beta, ln_param):
    """Forward pass for layer normalization.

    During both training and test-time, the incoming data is normalized per data-point,
    before being scaled by gamma and beta parameters identical to that of batch normalization.

    Note that in contrast to batch normalization, the behavior during train and test-time for
    layer normalization are identical, and we do not need to keep track of running averages
    of any sort.

    Input:
    - x: Data of shape (N, D)
    - gamma: Scale parameter of shape (D,)
    - beta: Shift paremeter of shape (D,)
    - ln_param: Dictionary with the following keys:
        - eps: Constant for numeric stability

    Returns a tuple of:
    - out: of shape (N, D)
    - cache: A tuple of values needed in the backward pass
    """
    out, cache = None, None
    eps = ln_param.get("eps", 1e-5)
    ###########################################################################
    # TODO: Implement the training-time forward pass for layer norm.          #
    # Normalize the incoming data, and scale and  shift the normalized data   #
    #  using gamma and beta.                                                  #
    # HINT: this can be done by slightly modifying your training-time         #
    # implementation of  batch normalization, and inserting a line or two of  #
    # well-placed code. In particular, can you think of any matrix            #
    # transformations you could perform, that would enable you to copy over   #
    # the batch norm code and leave it almost unchanged?                      #
    ###########################################################################

    # 在特征维度归一化，于批量大小独立。
    """
    LayerNorm 前向传播。
    和 BN 的差别只在 *统计的轴*：
      - BN: 对 axis=0（batch 维）统计 -> (D,) 形状
      - LN: 对 axis=1（特征维）统计 -> (N,1) 形状（每个样本一组统计）
    x:     (N, D)        一批 N 个样本、每个样本 D 维特征
    gamma: (D,)          对每个特征维做可学习的缩放（对所有样本共享）
    beta:  (D,)          对每个特征维做可学习的平移（对所有样本共享）
    返回：
      out: (N, D)        逐样本标准化后再仿射恢复
      cache: 反向所需的中间量

      

    LN 的定义就是“对每个样本自身的特征做零均值单位方差的标准化”。
    这一步是整条计算图的第一环：
    x → (mean, var) → x_hat → gamma/beta → out。
    相比 BN，唯一的区别就是统计的轴从 axis=0 换成了 axis=1。
    为了让后续广播自然，我们用 keepdims=True 把形状保持为 (N,1)，
    这样 (x - mean)、/(sqrt(var+eps)) 会自动按列广播到 (N,D)。
    """
    
    # 逐样本（axis=1）计算均值与方差：
    # keepdims=True 让它们保持 (N,1) 的形状，便于与 (N,D) 广播
    mean = np.mean(x, axis=1, keepdims=True)  
    var = np.var(x, axis=1, keepdims=True)

    # 标准化：对每个样本，把其 D 维特征减均值、除标准差
    x_normalized = (x - mean) / np.sqrt(var + eps)

    # 仿射恢复：对每个特征维使用同一组 gamma/beta（形状 (D,)）
    # NumPy 广播： (N,D)*(D,) -> (N,D)，(N,D)+(D,) -> (N,D)
    out = gamma * x_normalized + beta

    # 缓存：与你的BN版本保持一致的5元组（便于重用反向）
    cache = (x, x_normalized, mean, var + eps, gamma)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return out, cache


def layernorm_backward(dout, cache):
    """Backward pass for layer normalization.

    For this implementation, you can heavily rely on the work you've done already
    for batch normalization.

    Inputs:
    - dout: Upstream derivatives, of shape (N, D)
    - cache: Variable of intermediates from layernorm_forward.

    Returns a tuple of:
    - dx: Gradient with respect to inputs x, of shape (N, D)
    - dgamma: Gradient with respect to scale parameter gamma, of shape (D,)
    - dbeta: Gradient with respect to shift parameter beta, of shape (D,)
    """
    
    """
    LN 反向传播。
    思路：沿着 x -> mean/var -> x_hat -> (gamma,beta) -> out 的计算图逐步链式回传。
    和 BN 的主要差别是“对哪一维求和”的轴：这里所有“求和/平均”都在特征维 axis=1 上进行，
    因为 mean/var 是在 axis=1 上算出来的。
    """

    dx, dgamma, dbeta = None, None, None
    ###########################################################################
    # TODO: Implement the backward pass for layer norm.                       #
    #                                                                         #
    # HINT: this can be done by slightly modifying your training-time         #
    # implementation of batch normalization. The hints to the forward pass    #
    # still apply!                                                            #
    ###########################################################################
    x,x_normalized,mean,var_eps,gamma = cache #x_normalized就是标准化后的x
    N,D = dout.shape                          #N:样本数，D:特征维

    # 对最末端仿射 out = gamma * x_hat + beta 的梯度：
    # d(out)/d(gamma) = x_hat，d(out)/d(beta) = 1，d(out)/d(x_hat) = gamma
    dgamma = np.sum(dout * x_normalized, axis=0)   # (D,)  沿样本维求和（gamma 按特征共享）
    dbeta  = np.sum(dout,               axis=0)  # (D,)

    dx_hat = dout * gamma                  # (N,D)

    # x_hat = (x - mean) / sqrt(var+eps) 标准化
    inv_std = 1.0 / np.sqrt(var_eps)        # (N,1)

    # d_var（对每个样本的标量变量 var 的梯度）：沿着 var -> inv_std -> x_hat 回传
    # 公式来自 d(1/sqrt(v))/dv = -1/2 * v^(-3/2)
    d_var = np.sum(
        dx_hat * (x - mean) * (-0.5) * (var_eps ** -1.5), #(N,D) 
        axis=1, keepdims=True                             #->(N,1)
    )  

    # d_mean：x_hat 对 mean 的两条路径合并
    # 路径A：x_hat 对 (x-mean) 的 -inv_std 贡献
    # 路径B：mean 对 var 的间接贡献（var = mean((x-mean)^2)）再乘 d_var
    d_mean = np.sum(
        dx_hat * (-inv_std),                          #(N,D)
        axis=1, keepdims=True                         #->(N,1)
    ) + d_var * np.mean(-2.0 * (x - mean), axis=1, keepdims=True)  #(N,1)

    # 汇总到dx（把各分量对x的影响加起来）
    # 注意：对LN而言，均值/方差是在“特征维”上计算的，
    # 故均匀分摊时除数是D（不是N）。
    dx = dx_hat * inv_std #来自x_normalized的直接路径
    + d_var  * (2.0 / D) * (x - mean) #来自var路径
    + d_mean * (1.0 / D)             #来自mean路径                          
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx, dgamma, dbeta


def dropout_forward(x, dropout_param):
    """Forward pass for inverted dropout.

    Note that this is different from the vanilla version of dropout.
    Here, p is the probability of keeping a neuron output, as opposed to
    the probability of dropping a neuron output.
    See http://cs231n.github.io/neural-networks-2/#reg for more details.

    Inputs:
    - x: Input data, of any shape
    - dropout_param: A dictionary with the following keys:
      - p: Dropout parameter. We keep each neuron output with probability p.
      - mode: 'test' or 'train'. If the mode is train, then perform dropout;
        if the mode is test, then just return the input.
      - seed: Seed for the random number generator. Passing seed makes this
        function deterministic, which is needed for gradient checking but not
        in real networks.

    Outputs:
    - out: Array of the same shape as x.
    - cache: tuple (dropout_param, mask). In training mode, mask is the dropout
      mask that was used to multiply the input; in test mode, mask is None.
    """
    # 分别实现两种模式的 dropout：
    # 训练模式：根据保留概率 p，丢弃 1-p 的神经元
    # 测试模式：直接返回输入数据
    p, mode = dropout_param["p"], dropout_param["mode"]
    if "seed" in dropout_param:
        np.random.seed(dropout_param["seed"])
        

    mask = None
    out = None

    if mode == "train":
        #######################################################################
        # TODO: Implement training phase forward pass for inverted dropout.   #
        # Store the dropout mask in the mask variable.                        #
        #######################################################################
        #这是 “反向丢弃（inverted dropout）” 的核心一行。它一口气做了三件事：

        # 生成跟x同形状的随机数；
        # 用阈值p（保留概率）把它变成 0/1 的二值蒙版；
        # 把1再除以p做缩放，让期望不变。
        mask = (np.random.rand(*x.shape)<p) /p # 布尔数组，*是解包运算符：
        # 把形状元组 (N, C, H, W) 拆成位置参数 N, C, H, W 逐个传进去。

        # 为什么要除以p？这是inverted dropout的关键：
        # 训练时半数（期望）为0，另一半乘1/p——这样期望不变：
        # E[out] = p * (x * 1/p) + (1-p) * (x * 0) = x
        
        # ✅正确：np.random.rand(*x.shape)
        # 等价于np.random.rand(N, C, H, W)，返回形状和x一样的随机数组。

        # ❌错误：np.random.rand(x.shape)
        # 这会把一个元组当成第一个位置参数传入，rand 不认
        
        
        out = x * mask

        #######################################################################
        #                           END OF YOUR CODE                          #
        #######################################################################
    elif mode == "test":
        #######################################################################
        # TODO: Implement the test phase forward pass for inverted dropout.   #
        #######################################################################
        out = x
        #######################################################################
        #                            END OF YOUR CODE                         #
        #######################################################################

    cache = (dropout_param, mask)
    out = out.astype(x.dtype, copy=False)

    return out, cache


def dropout_backward(dout, cache):
    """Backward pass for inverted dropout.

    Inputs:
    - dout: Upstream derivatives, of any shape
    - cache: (dropout_param, mask) from dropout_forward.
    """
    # 只对保留下来的神经元施加上游导数。
    dropout_param, mask = cache
    mode = dropout_param["mode"]

    dx = None
    if mode == "train":
        #######################################################################
        # TODO: Implement training phase backward pass for inverted dropout   #
        #######################################################################
        dx = dout * mask
        #######################################################################
        #                          END OF YOUR CODE                           #
        #######################################################################
    elif mode == "test":
        dx = dout
    return dx


def conv_forward_naive(x, w, b, conv_param):
    """A naive implementation of the forward pass for a convolutional layer.

    The input consists of N data points, each with C channels, height H and
    width W. We convolve each input with F different filters, where each filter
    spans all C channels and has height HH and width WW.

    Input:
    - x: Input data of shape (N, C, H, W)
    - w: Filter weights of shape (F, C, HH, WW)
    - b: Biases, of shape (F,)
    - conv_param: A dictionary with the following keys:
      - 'stride': The number of pixels between adjacent receptive fields in the
        horizontal and vertical directions.
      - 'pad': The number of pixels that will be used to zero-pad the input.

    During padding, 'pad' zeros should be placed symmetrically (i.e equally on both sides)
    along the height and width axes of the input. Be careful not to modfiy the original
    input x directly.

    Returns a tuple of:
    - out: Output data, of shape (N, F, H', W') where H' and W' are given by
      H' = 1 + (H + 2 * pad - HH) / stride
      W' = 1 + (W + 2 * pad - WW) / stride
    - cache: (x, w, b, conv_param)
    """
    # 确定输出尺寸（由输入尺寸、滤波器尺寸、步幅stride、填充pad决定）
    # 对输入做零填充（padding），保证边缘也能被滤波器“照顾到”
    # 在空间上滑动滤波器，取出每个感受野窗口，
    # 与对应滤波器逐元素相乘后求和，再加偏置。
    """
    x: 输入图像，形状 (N, C, H, W)
       N: batch 大小；C: 通道数；H/W: 高/宽
    w: 卷积核（滤波器）权重，形状 (F, C, HH, WW)
       F: 滤波器个数（输出通道）；每个核跨越所有输入通道 C
    b: 偏置，形状 (F,)
    conv_param: {'stride': int, 'pad': int}
    返回:
      out: (N, F, H_out, W_out)
      cache: 供反传使用的元组
    """
  # np.pad 是什么、为什么要用？

  # 是什么：NumPy 的“数组边界填充”函数。用法：
  # np.pad(arr, pad_width=((前填,后填), (前填,后填), ...), mode='constant', constant_values=0)

  # 为什么要用：卷积核在边缘处也要有完整的感受野，否则输出会自然变小。 
  # 例如 pad=1、3×3 核时，把原图四周补一圈 0，这样输出大小会更可控，且边缘像素也能被充分利用。

  # 为什么是对称填充：题目规定 “symmetrically (equally on both sides)”，保证卷积核居中滑动时上下左右对齐。

  # np.zeros 是什么、为什么要用？

  # 是什么：创建给定形状的全零数组（并指定 dtype）。

  # 为什么要用：预分配输出内存，比在循环里不断扩展数组高效得多（避免频繁的内存拷贝/重分配）。
  # 卷积输出的形状我们一开始就能算出 (N, F, H_out, W_out)，所以用 np.zeros 开好，再往里赋值即可。

  # 为什么要 reshape（你写成 “resharp”）？

  # 截取的 window 是形状 (C, HH, WW) 的小块；滤波器 w[f] 也是 (C, HH, WW)。

  # 卷积的数学运算在这一小块上就是逐元素相乘后求和

  # np.pad(...)：在 H/W 轴两边补零（对称），保证边界能卷积到；

  # np.zeros((N, F, H_out, W_out))：预分配输出张量，按计算好的尺寸；

  # reshape：把 (C,HH,WW) 展平成一维向量，窗口·滤波器的乘加就成了点积，直观且省掉重复 reshape 的开销。


    out = None
    ###########################################################################
    # TODO: Implement the convolutional forward pass.                         #
    # Hint: you can use the function np.pad for padding.                      #
    ###########################################################################
    N,C,H,W = x.shape
    F,_,HH,WW = w.shape

    stride = conv_param['stride']
    pad = conv_param['pad']

    # 计算输出空间尺寸（标准公式）
    # H' = 1 + (H + 2*pad - HH) / stride
    # W' = 1 + (W + 2*pad - WW) / stride
    # 注意：必须是可整除的，否则“滑不齐”

    H_out = 1 + (H + 2 * pad - HH) // stride
    W_out = 1 + (W + 2 * pad - WW) // stride

    # 对输入做零填充（padding）
    # np.pad 的第二个参数是“每个轴在前后各填多少个单元”
    # 对应 x 的 4 个轴：(N, C, H, W)
    # 我们只在 H/W 轴上填 pad，其它轴不填（0,0）
    # mode='constant' 表示用常数填充（默认为 0）
    x_pad = np.pad(x,((0,0),(0,0),(pad,pad),(pad,pad)),mode='constant')#参考教程补完
    # x_padded 的形状是 (N, C, H+2*pad, W+2*pad)，
    # 轴依次是：样本、通道、高、宽。

    # 预分配输出张量（全部置零）
    # np.zeros是NumPy的“创建数组”函数之一，它高效地开出一块连续内存
    # 这么做比不断append要快太多
    out = np.zeros((N, F, H_out, W_out))

    # 为了更快地做“窗口 · 滤波器”的点积：
    # 把每个滤波器 (C, HH, WW) 展平成一行向量 (C*HH*WW,)
    # 这样 window 也展平成同长度的向量后，逐元素乘 + sum 就是点积
    w_reshaped = w.reshape(F, -1)  # (F, C*HH*WW) AI修正

    # 四重循环：逐样本、逐滤波器、逐输出位置（i,j）做卷积
    for n in range(N):  # 遍历每个样本
        for f in range(F):  
            for i in range(H_out):
                for j in range(W_out):
                    # 当前输出格点(i,j)对应的输入感受野窗口：
                    # 起点坐标=i*stride/j*stride，窗口大小HHxWW，通道为全部C
                    hs = i * stride #高方向起点
                    ws = j * stride #宽方向起点
                    # 当你在输出上向右移动一步（j += 1），
                    # 输入上的窗口就向右平移 stride 个像素；向下移动同理
                    window = x_pad[n, :, hs:hs+HH, ws:ws+WW]  # (C, HH, WW)
                    # 对第 n 张图，取所有通道（第二维 :），
                    # 再取高方向 [hs : hs+HH]、宽方向 [ws : ws+WW] 的这块子阵列。
                    # 得到的 window 形状是 (C, HH, WW)：这正好与单个滤波器 w[f] 的形状一致。
                    # x_padded 的形状是 (N, C, H+2*pad, W+2*pad)，
                    # 轴依次是：样本、通道、高、宽。
                    
                    #start:stop:step：省略 step 默认 1；省略 start/stop 默认到头。
                    # hs:hs+HH 就是从 hs 开始取 HH 个元素。

                    # 左闭右开：索引到stop-1为止。等价slice(None)，
                    # 表示“这一维不缩减，保留全部”。

                    # 整数索引会降维：x[n, ...] 会把第 1 维去掉；想保留维度可以写 x[n:n+1, ...] 或 x[[n], ...]。

                    # 下一步就是把 window 与滤波器 w[f] 逐元素相乘并求和（点积），
                    # 再加偏置 b[f]，作为 out[n, f, i, j]。
                    #以下为AI修正
                    window_reshaped = window.reshape(1,-1)  # (C*HH*WW,)
                    # window：从 x_padded 切出来的感受野窗口，形状 (C, HH, WW)。
                    # reshape(1,-1)→(1,C*HH*WW),即一行K维向量（K=C*HH*WW）。
                    # (1,K)×(K,)的逐元素乘会广播成(1,K),再sum出一个标量,非常自然。

                    out[n,f,i,j] =  np.sum(window_reshaped*w_reshaped[f,:])+b[f]# (1,K) @ (K,) -> (1,)
                    # +b[f] → 加偏置（标量），就是该格点的最终输出。
                    # window_row：(1, K)
                    # w_reshaped[f, :]：(K,)
                    # window_row*w_reshaped[f,:]→广播到(1,K),逐元素乘

    #所以在 cache 里直接放“带 pad 的版本”，省得在 backward 时重新 pad 一次，而且形状更容易对上。

    ##########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    cache = (x_pad, w, b, conv_param)
    return out, cache


def conv_backward_naive(dout, cache):
    """A naive implementation of the backward pass for a convolutional layer.

    Inputs:
    - dout: Upstream derivatives.
    - cache: A tuple of (x, w, b, conv_param) as in conv_forward_naive

    Returns a tuple of:
    - dx: Gradient with respect to x
    - dw: Gradient with respect to w
    - db: Gradient with respect to b
    """
    # 分别对 x，w，b 求导：
    dx, dw, db = None, None, None
    ###########################################################################
    # TODO: Implement the convolutional backward pass.                        #
    ###########################################################################
    x_pad, w, b, conv_param = cache
    N,C,H,W = x_pad.shape
    F,_,HH,WW = w.shape

    # 在反向里，最稳的做法是直接从 dout 的形状读：dout.shape == (N, F, H_out, W_out)
    _,_,H_out,W_out = dout.shape

    stride = conv_param['stride']#步幅
    pad = conv_param['pad']

    dx = np.zeros_like(x_pad)  # (N, C, H+2*pad, W+2*pad)
    dw = np.zeros_like(w)  # (F, C, HH, WW)
    db = np.zeros_like(b)  # (F,)
    for n in range(N):  # 遍历每个样本
        for f in range(F):  
            for i in range(H_out):
                for j in range(W_out):
                    # 以下为AI修正
                    # 从填充后的输入x_pad中,取出与输出格点(i,j)对应的感受野窗口,形状(C,HH,WW);和某个滤波器w[f]的形状完全一致。
                    # ∂L/∂window += dout*(∂out/∂window) = dout*w[f]（逐元素乘）
                    window = x_pad[n, :, i*stride:i*stride+HH, j*stride:j*stride+WW]  # (C, HH, WW)

                    dx[n, :, i * stride:i * stride + HH, j * stride:j * stride + WW] += dout[n, f, i, j] * w[f]                    
                    # 把该位置的上游梯度dout[n,f,i,j],按局部导数分别撒回到输入窗口、卷积核权重、偏置上；

                    dw[f] += dout[n,f,i,j] * window
                    db[f] += dout[n,f,i,j]

    dx = dx[:, :, pad:H-pad,pad:W-pad]
    # 循环结束后,把在“填充坐标系”里累计的dx裁掉pad,恢复成原始输入大小。
    
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx, dw, db


def max_pool_forward_naive(x, pool_param):
    """A naive implementation of the forward pass for a max-pooling layer.

    Inputs:
    - x: Input data, of shape (N, C, H, W)
    - pool_param: dictionary with the following keys:
      - 'pool_height': The height of each pooling region
      - 'pool_width': The width of each pooling region
      - 'stride': The distance between adjacent pooling regions

    No padding is necessary here, eg you can assume:
      - (H - pool_height) % stride == 0
      - (W - pool_width) % stride == 0

    Returns a tuple of:
    - out: Output data, of shape (N, C, H', W') where H' and W' are given by
      H' = 1 + (H - pool_height) / stride
      W' = 1 + (W - pool_width) / stride
    - cache: (x, pool_param)
    """
    out = None
    ###########################################################################
    # TODO: Implement the max-pooling forward pass                            #
    ###########################################################################
    N,C,H,W = x.shape
    pool_height = pool_param['pool_height'] 
    pool_width = pool_param['pool_width']
    stride = pool_param['stride']

    H_out = 1 + (H - pool_height) // stride 
    W_out = 1 + (W - pool_width) // stride
    out = np.zeros((N,C,H_out,W_out))

    for n in range(N):
        for c in range(C):
            for i in range(H_out):
                for j in range(W_out):
                    
                    window = x[n,c,i*stride:i*stride+pool_height,j*stride:j*stride+pool_width]
                    out[n,c,i,j] = np.max(window)
                    #对这个小窗口里所有像素取最大值，把它作为该位置的池化结果
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    cache = (x, pool_param)
    return out, cache


def max_pool_backward_naive(dout, cache):
    """A naive implementation of the backward pass for a max-pooling layer.

    Inputs:
    - dout: Upstream derivatives
    - cache: A tuple of (x, pool_param) as in the forward pass.

    Returns:
    - dx: Gradient with respect to x
    """
    dx = None
    ###########################################################################
    # TODO: Implement the max-pooling backward pass                           #
    ###########################################################################
    x,pool_param = cache

    dx = np.zeros_like(x)# (N,C,H,W)初始化,报错后补加

    N,C,H,W = x.shape
    _,_,H_out,W_out = dout.shape

    pool_height = pool_param['pool_height']
    pool_width = pool_param['pool_width']
    stride = pool_param['stride']

    for n in range(N):
        for c in range(C):
            for i in range(H_out):
                for j in range(W_out):
                    window = x[n,c,i*stride:i*stride+pool_height,j*stride:j*stride+pool_width]
                    # 把上游标量dout[n,c,i,j] 分配回窗口中那个产生最大值的元素（其它位置梯度为0）
                    # 因此我们需要知道窗口内哪些索引是最大值
                    mask = (window == np.max(window))  # (pool_height, pool_width)
                    # window == np.max(window)是逐元素比较

                    # NumPy的广播机制会让window（形状(ph, pw)）和 np.max(window)（标量）进行逐元素比较，结果是一个 布尔矩阵，形状和 window 一样。

                    # 布尔矩阵，shape = (pool_height, pool_width)

                    dx[n,c,i*stride:i*stride + pool_height,j*stride:j*stride + pool_width] += dout[n,c,i,j]*mask
                    # 找到这个小窗口里最大值的索引位置，把上游梯度传给这个位置，其他位置梯度为0
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx


def spatial_batchnorm_forward(x, gamma, beta, bn_param):
    """Computes the forward pass for spatial batch normalization.

    Inputs:
    - x: Input data of shape (N, C, H, W)
    - gamma: Scale parameter, of shape (C,)
    - beta: Shift parameter, of shape (C,)
    - bn_param: Dictionary with the following keys:
      - mode: 'train' or 'test'; required
      - eps: Constant for numeric stability
      - momentum: Constant for running mean / variance. momentum=0 means that
        old information is discarded completely at every time step, while
        momentum=1 means that new information is never incorporated. The
        default of momentum=0.9 should work well in most situations.
      - running_mean: Array of shape (D,) giving running mean of features
      - running_var Array of shape (D,) giving running variance of features

    Returns a tuple of:
    - out: Output data, of shape (N, C, H, W)
    - cache: Values needed for the backward pass
    """ 
    # 做一次“坐标变换 → 计算 → 逆变换”
    # 把问题改写成我们已经会的形状
    # 复用现成的 BN 反向
    # 把梯度变回原坐标系
    out, cache = None, None

    ###########################################################################
    # TODO: Implement the forward pass for spatial batch normalization.       #
    #                                                                         #
    # HINT: You can implement spatial batch normalization by calling the      #
    # vanilla version of batch normalization you implemented above.           #
    # Your implementation should be very short; ours is less than five lines. #
    ###########################################################################
    N,C,H,W = x.shape

    #以下为AI修正

    # np.moveaxis是NumPy里专门用来“把某些轴挪到新位置”的函数。它不像reshape改变元素个数或数据顺序，
    # 而是像给维度做“插拔重排”;通常返回的是视图（view），不复制数据。
    # 数组；要移动的轴/轴组（可以是整数或整型元组/列表，支持负索引）；
    # 对应地把这些轴移到的新位置（同样可为整数或元组/列表，和 source 一一对应）
    x = np.moveaxis(x,1,-1).reshape(-1,C) #数组，要移动的轴/轴组，对应地把这些轴移到的新位置
    # 普通的BatchNorm实现（batchnorm_forward/backward）只会处理二维输入，形状约定是(N',D)：
    # N'是“样本数”（第一维上求均值/方差）；
    # D是“特征维”（第二维，每个特征各自一组γ/β）。
    # 而“空间版”输入/梯度是四维 (N, C, H, W)。在空间 BN里，“每个通道 C 独立做 BN”，统计要跨越 N×H×W 这三维。
    # 所以我们要把 (N, H, W) 这三维折叠成一维当作 N'，让 C 当作 D：
    # reshape(a, (-1, C)) 会把总元素个数除以C，剩下的那一部分全塞给-1那一维。
   
    out,cache = batchnorm_forward(x,gamma,beta,bn_param)
    # 反向回来需要按相反顺序撤销：
    # 先撤销 reshape：把 (N·H·W, C) 还原成 (N, H, W, C)，
    # 再撤销 moveaxis：把通道轴从最后移回到第 2 轴，得到 (N, C, H, W)。
    
    #一定要还原
    out = np.moveaxis(out.reshape(N, H, W, C), -1, 1)


    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################

    return out, cache


def spatial_batchnorm_backward(dout, cache):
    """Computes the backward pass for spatial batch normalization.

    Inputs:
    - dout: Upstream derivatives, of shape (N, C, H, W)
    - cache: Values from the forward pass

    Returns a tuple of:
    - dx: Gradient with respect to inputs, of shape (N, C, H, W)
    - dgamma: Gradient with respect to scale parameter, of shape (C,)
    - dbeta: Gradient with respect to shift parameter, of shape (C,)
    """

    dx, dgamma, dbeta = None, None, None

    ###########################################################################
    # TODO: Implement the backward pass for spatial batch normalization.      #
    #                                                                         #
    # HINT: You can implement spatial batch normalization by calling the      #
    # vanilla version of batch normalization you implemented above.           #
    # Your implementation should be very short; ours is less than five lines. #
    ###########################################################################
    N,C,H,W = dout.shape
    dout = np.moveaxis(dout,1,-1).reshape(-1,C)
    dx,dgamma,dbeta = batchnorm_backward(dout,cache)
    # 一定要还原
    dx = np.moveaxis(dx.reshape(N, H, W, C), -1, 1)




    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################

    return dx, dgamma, dbeta


def spatial_groupnorm_forward(x, gamma, beta, G, gn_param):
    """Computes the forward pass for spatial group normalization.
    
    In contrast to layer normalization, group normalization splits each entry in the data into G
    contiguous pieces, which it then normalizes independently. Per-feature shifting and scaling
    are then applied to the data, in a manner identical to that of batch normalization and layer
    normalization.

    Inputs:
    - x: Input data of shape (N, C, H, W)
    - gamma: Scale parameter, of shape (1, C, 1, 1)
    - beta: Shift parameter, of shape (1, C, 1, 1)
    - G: Integer mumber of groups to split into, should be a divisor of C
    - gn_param: Dictionary with the following keys:
      - eps: Constant for numeric stability

    Returns a tuple of:
    - out: Output data, of shape (N, C, H, W)
    - cache: Values needed for the backward pass
    """
    out, cache = None, None
    eps = gn_param.get("eps", 1e-5)
    ###########################################################################
    # TODO: Implement the forward pass for spatial group normalization.       #
    # This will be extremely similar to the layer norm implementation.        #
    # In particular, think about how you could transform the matrix so that   #
    # the bulk of the code is similar to both train-time batch normalization  #
    # and layer normalization!                                                #
    ###########################################################################
    N,C,H,W = x.shape
    # 以下为AI修正

    # N：batch size（一次喂给网络的图片张数）。
    # C：通道数（channels），比如 RGB=3，或者某层的 32/64/128 个特征图。
    # H, W：空间尺寸（height, width）。
    # G：要把通道分成多少组（groups）。必须让 C 能被 G 整除。
    # C // G：整除后的“每组包含的通道数”。比如 C=32、G=8，则 C//G=4，表示每组4个通道。这里的 // 是 Python 的“整除”运算符。
    x = x.reshape(N, G, C//G, H, W)
    # 这一步把原本的 (N, C, H, W) 里的 通道维 C 切成两维：
    # G（组的个数）和 C//G（每组的通道数）。

    # 我们把 C 拆成了两维 (G, C//G)，因此临时出现了第 5 维。
    # 这正是 GroupNorm 的分组关键。后面再 reshape 回去
    # GroupNorm 的“组”就是在通道上分的,而不是样本或像素。
    # 因为在卷积里，通道代表不同的特征图/滤波器输出，把它们按组归一化
    
    mean = np.mean(x,axis=(2,3,4),keepdims=True)
    var = np.var(x,axis=(2,3,4),keepdims=True)
    # 只在轴 2、3、4 上做统计（= 组内通道 × 高 × 宽），
    # 不跨样本（轴0）、也不跨组（轴1）
    # 每个样本、每个通道组各自算一套统计量（均值/方差），而不是跨样本或跨组。
    # 好处:不依赖batch大小（不在N维统计）,保持卷积的平移一致性（不在N/G之外杂糅别的维度）
    # 并且通过keepdims=True让后续标准化时能自然广播到整块(C//G, H, W)。

    x_normalized = (x - mean)/ np.sqrt(var+eps)
    x_normalized = x_normalized.reshape(N,C,H,W)

    out = gamma * x_normalized + beta

    cache = (x,x_normalized,mean,var+eps,gamma,G)
    # 只存反向真的会用到的量
    # 为啥不存beta？dβ=sum(dout)与beta的取值无关，不需要存。
    # 为啥存的是var+eps而不是var？这样反向直接用，
    # 避免每次都再加eps，也保证数值稳定性与前向一致。

    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return out, cache


def spatial_groupnorm_backward(dout, cache):
    """Computes the backward pass for spatial group normalization.

    Inputs:
    - dout: Upstream derivatives, of shape (N, C, H, W)
    - cache: Values from the forward pass

    Returns a tuple of:
    - dx: Gradient with respect to inputs, of shape (N, C, H, W)
    - dgamma: Gradient with respect to scale parameter, of shape (1, C, 1, 1)
    - dbeta: Gradient with respect to shift parameter, of shape (1, C, 1, 1)
    """
    dx, dgamma, dbeta = None, None, None

    ###########################################################################
    # TODO: Implement the backward pass for spatial group normalization.      #
    # This will be extremely similar to the layer norm implementation.        #
    ###########################################################################
    
    N,C,H,W = dout.shape
    x,x_normalized,mean,var_plus_eps,gamma,G = cache
    x = x.reshape(N,G,C//G,H,W)
    dx_normalized = (dout * gamma).reshape(N,G,C//G,H,W)
    # 下面看不懂了，AI生成

    # sum/mean 是“约简”：把共享维度上的所有贡献累加/平均，这是计算参数梯度和统计量反传时必须的数学步骤。
    # reshape/moveaxis 是“重排”：只改外观，不做合并。它们常用于把“组维”显式化（比如从 (N,C,H,W) 变 (N,G,C//G,H,W)），
    # 但真正的梯度汇总必须靠 sum/mean。
    # 代码里两者都用到了：先 reshape 暴露组维，再 sum 在“组内通道×空间”上做约简；回到输出时再 reshape 折回原状。

    # 前向最后一层是逐通道仿射：𝑦=𝛾⋅𝑥^+𝛽
    # γ,β 只有 C 个通道参数（形状 (1,C,1,1)），
    # 但它们被所有样本N、所有空间位置H×W共享。
    # 共享意味着：这些位置上的损失贡献要累加到同一参数上。                                                                      

    dgamma = np.sum(dout * x_normalized,axis=(0,2,3),keepdims=True)
    dbeta = np.sum(dout,axis=(0,2,3),keepdims=True)

    d_var = np.sum(dx_normalized*(x-mean)*-0.5*np.power(var_plus_eps,-1.5),axis=(2,3,4),keepdims=True)
    d_mean = np.sum(dx_normalized / -np.sqrt(var_plus_eps),axis=(2, 3, 4), keepdims=True) + \
             d_var * np.mean(-2 * (x - mean),axis=(2, 3, 4), keepdims=True) / (C//G*H*W)
    dx = dx_normalized/np.sqrt(var_plus_eps)+d_mean
    dx = dx.reshape(N,C,H,W)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx, dgamma, dbeta
