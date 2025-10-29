import numpy as np

# 超参数
# TODO: You can change the hyperparameters here
lr = 3.3e-1  # 学习率
wd = 1e-2  # l2正则化项系数



def predict(X, weight, bias):
    """
    使用输入的weight和bias，预测样本X是否为数字0。
    @param X: (n, d) 每行是一个输入样本。n: 样本数量, d: 样本的维度
    @param weight: (d,)
    @param bias: (1,)
    @return: (n,) 线性模型的输出，即wx+b
    """
    # TODO: YOUR CODE HERE
    return np.dot(X, weight) + bias

def sigmoid(x):
    return 1 / (np.exp(-x) + 1)


def step(X, weight, bias, Y):
    """
    单步训练, 进行一次forward、backward和参数更新
    @param X: (n, d) 每行是一个训练样本。 n: 样本数量， d: 样本的维度
    @param weight: (d,)
    @param bias: (1,)
    @param Y: (n,) 样本的label, 1表示为数字0, -1表示不为数字0
    @return:
        haty: (n,) 模型的输出, 为正表示数字为0, 为负表示数字不为0
        loss: (1,) 由交叉熵损失函数计算得到
        weight: (d,) 更新后的weight参数
        bias: (1,) 更新后的bias参数
    """
    # TODO: YOUR CODE HERE
    # n = X.shape[0]
    # haty = predict(X, weight, bias)
    # prob = sigmoid(Y * haty)  # Using Y ∈ {-1,1} formulation
    
    # # Compute loss (log loss)
    # loss = np.mean(np.log(1 + np.exp(-Y * haty)))
    
    # # Compute gradients
    # dloss = -Y * (1 - prob) / n
    # grad_weight = X.T @ dloss + wd * weight  # Add L2 regularization
    # grad_bias = np.sum(dloss)
    
    # # Update parameters
    # weight = weight - lr * grad_weight
    # bias = bias - lr * grad_bias
    
    # return haty, loss, weight, bias
    n = X.shape[0]
    haty = predict(X, weight, bias)
    
    # 数值稳定的损失计算
    z = Y * haty
    # 使用log-sum-exp技巧防止溢出
    max_z = np.maximum(0, z)  # 获取最大值用于稳定性
    loss = np.mean(np.log(1 + np.exp(-np.abs(z))) + np.maximum(-z, 0))
    
    # 计算梯度
    # 使用原始sigmoid函数但限制输入范围
    clipped_z = np.clip(z, -100, 100)  # 防止sigmoid输入过大/过小
    prob = sigmoid(clipped_z)
    dloss = -Y * (1 - prob) / n
    
    # 梯度更新 (添加L2正则化)
    grad_weight = X.T @ dloss + wd * weight
    grad_bias = np.sum(dloss)
    
    # 参数更新
    weight = weight - lr * grad_weight
    bias = bias - lr * grad_bias
    
    return haty, loss, weight, bias