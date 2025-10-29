import mnist
from copy import deepcopy
from typing import List
from autograd.BaseGraph import Graph
from autograd.utils import buildgraph
from autograd.BaseNode import *

# 超参数
# TODO: You can change the hyperparameters here
# 超参数
lr = 2e-3   # Increased learning rate from 1e-3
wd1 = 1e-4  # Increased L1 regularization from 1e-5
wd2 = 1e-4  # Increased L2 regularization from 1e-5

def buildGraph(Y):
    """
    建图
    @param Y: n 样本的label
    @return: Graph类的实例，建好的图
    """
    nodes = [StdScaler(mnist.mean_X, mnist.std_X), Linear(mnist.num_feat, mnist.num_class), LogSoftmax(), NLLLoss(Y)]
    graph=Graph(nodes)
    return graph