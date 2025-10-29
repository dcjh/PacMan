from numpy.random import rand
import mnist
from answerTree import *
import numpy as np

# 超参数
# TODO: You can change the hyperparameters here
num_tree = 10     # 树的数量
ratio_data = 0.7   # 采样的数据比例
ratio_feat = 0.07 # 采样的特征比例
hyperparams = {
    "depth":20, 
    "purity_bound":0.03,
    "gainfunc": gain
    } # 每颗树的超参数


def buildtrees(X, Y):
    """
    构建随机森林
    @param X: n*d, 每行是一个输入样本。 n: 样本数量， d: 样本的维度
    @param Y: n, 样本的label
    @return: List of DecisionTrees, 随机森林
    """
    # TODO: YOUR CODE HERE
    # 提示：整体流程包括样本扰动、属性扰动和预测输出
    trees = []
    n_samples = X.shape[0]
    n_features = X.shape[1]
    
    for _ in range(num_tree):
        # 1. 真正的Bootstrap采样 (带替换)
        sample_indices = np.random.choice(n_samples, int(n_samples*ratio_data), replace=True)
        X_sample = X[sample_indices]
        Y_sample = Y[sample_indices]
        
        # 2. 更激进的特征采样 (对于784维MNIST)
        n_selected = max(1, int(np.sqrt(n_features)))  # 使用平方根规则
        feat_indices = np.random.choice(n_features, n_selected, replace=False)
        
        # 3. 构建树
        tree = buildTree(
            X_sample,
            Y_sample,
            list(range(X.shape[1])),
            hyperparams["depth"],
            hyperparams["purity_bound"],
            hyperparams["gainfunc"]
        )
        tree.feat_indices = feat_indices
        trees.append(tree)
    
    return trees

def infertrees(trees, X):
    """
    随机森林预测
    @param trees: 随机森林
    @param X: n*d, 每行是一个输入样本。 n: 样本数量， d: 样本的维度
    @return: n, 预测的label
    """
    pred = [inferTree(tree, X)  for tree in trees]
    pred = list(filter(lambda x: not np.isnan(x), pred))
    upred, ucnt = np.unique(pred, return_counts=True)
    return upred[np.argmax(ucnt)]
