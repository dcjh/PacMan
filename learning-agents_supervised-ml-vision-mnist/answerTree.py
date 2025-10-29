import numpy as np
from copy import deepcopy
from typing import List, Callable

EPS = 1e-6

# 超参数，分别为树的最大深度、熵的阈值、信息增益函数
# TODO: You can change or add the hyperparameters here
hyperparams = {
    "depth": 6, 
    "purity_bound": 1e-2, 
    "gainfunc": "negginiDA" 
    }

# changing divmod to avoid overflow
original_divmod = np.divmod
def custom_divmod(x, bin):
    return original_divmod(x, 128)

np.divmod = custom_divmod

def entropy(Y: np.ndarray):
    """
    计算熵
    @param Y: (n,), 标签向量
    @return: 熵
    """
    # TODO: YOUR CODE HERE
    _, counts = np.unique(Y, return_counts=True)
    p = counts / Y.shape[0]
    return -np.sum(np.multiply(p, np.log2(p + EPS))) 


def gain(X: np.ndarray, Y: np.ndarray, idx: int):
    """
    计算信息增益
    @param X: (n, d), 每行是一个输入样本。 n: 样本数量， d: 样本的维度
    @param Y: (n,), 样本的label
    @param idx: 第idx个特征
    @return: 信息增益
    """
    feat = X[:, idx]
    ufeat, featcnt = np.unique(feat, return_counts=True)
    featp = featcnt / feat.shape[0]
    ret = 0
    # TODO: YOUR CODE HERE
    for i, u in enumerate(ufeat):
        mask = (feat == u)
        ret -= featp[i] * entropy(Y[mask])
    return ret


def gainratio(X: np.ndarray, Y: np.ndarray, idx: int):
    """
    计算信息增益比
    @param X: (n, d), 每行是一个输入样本。 n: 样本数量， d: 样本的维度
    @param Y: (n,), 样本的label
    @param idx: 第idx个特征
    @return: 信息增益比
    """
    ret = gain(X, Y, idx) / (entropy(X[:, idx]) + EPS)
    return ret


def giniD(Y: np.ndarray):
    """
    计算基尼指数
    @param Y: (n,), 样本的label
    @return: 基尼指数
    """
    u, cnt = np.unique(Y, return_counts=True)
    p = cnt / Y.shape[0]
    return 1 - np.sum(np.multiply(p, p))


def negginiDA(X: np.ndarray, Y: np.ndarray, idx: int):
    """
    计算负的基尼指数增益
    @param X: (n, d), 每行是一个输入样本。 n: 样本数量， d: 样本的维度
    @param Y: (n,), 样本的label
    @param idx: 第idx个特征
    @return: 负的基尼指数增益
    """
    feat = X[:, idx]
    ufeat, featcnt = np.unique(feat, return_counts=True)
    featp = featcnt / feat.shape[0]
    ret = 0
    for i, u in enumerate(ufeat):
        mask = (feat == u)
        ret -= featp[i] * giniD(Y[mask])
    ret += giniD(Y)  # 调整为正值，便于比较
    return ret


class Node:
    """
    决策树中使用的节点类
    """
    def __init__(self): 
        self.children = {}          # 子节点列表，其中key是特征的取值，value是子节点（Node）
        self.featidx: int = None    # 用于划分的特征
        self.label: int = None      # 叶节点的标签

    def isLeaf(self):
        """
        判断是否为叶节点
        @return: bool, 是否为叶节点
        """
        return len(self.children) == 0


def buildTree(X: np.ndarray, Y: np.ndarray, unused: List[int], depth: int, purity_bound: float, gainfunc: Callable, prefixstr=""):
    """
    递归构建决策树。
    @params X: (n, d), 每行是一个输入样本。 n: 样本数量， d: 样本的维度
    @params Y: (n,), 样本的label
    @params unused: List of int, 未使用的特征索引
    @params depth: int, 树的当前深度
    @params purity_bound: float, 熵的阈值
    @params gainfunc: Callable, 信息增益函数
    @params prefixstr: str, 用于打印决策树结构
    @return: Node, 决策树的根节点
    """
    
    max_depth = depth
    depth = 0
    
    def recurse(X, Y, unused, depth):
        root = Node()
        u, ucnt = np.unique(Y, return_counts=True)
        root.label = u[np.argmax(ucnt)]
        # print(prefixstr, f"label {root.label} numbers {u} count {ucnt}") #可用于debug
        # 当达到终止条件时，返回叶节点
        # TODO: YOUR CODE HERE
        
        # Base case: return leaf node if termination condition is met
        if (len(np.unique(Y)) == 1 or
            len(unused) == 0 or
            depth >= hyperparams["depth"] or
            entropy(Y) <= purity_bound):
                return root
        
        # Compute the gain for each feature and select the best feature
        gain_values = [gainfunc(X, Y, feature_idx) for feature_idx in unused]
        best_feature_idx = np.argmax(gain_values)

        # Assign the best feature index to the root node
        root.featidx = unused[best_feature_idx]

        # Update the unused feature list by removing the selected feature
        unused = deepcopy(unused)
        unused.pop(best_feature_idx)

        # Get the values of the selected feature and the unique feature values
        selected_feature = X[:, root.featidx]
        unique_feature_values = np.unique(selected_feature)
        
        # 按选择的属性划分样本集，递归构建决策树
        # 提示：可以使用prefixstr来打印决策树的结构
        # TODO: YOUR CODE HERE
        for val in np.unique(selected_feature):
            mask = (selected_feature == val)
            child = recurse(X[mask], Y[mask], unused, depth + 1)
            root.children[val] = child
        return root
    
    return recurse(X, Y, unused, depth)


def inferTree(root: Node, x: np.ndarray):
    """
    利用建好的决策树预测输入样本为哪个数字
    @param root: 当前推理节点
    @param x: d*1 单个输入样本
    @return: int 输入样本的预测值
    """
    if root.isLeaf():
        return root.label
    child = root.children.get(x[root.featidx], None)
    return root.label if child is None else inferTree(child, x)

