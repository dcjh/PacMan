import mnist
from copy import deepcopy
from typing import List
from autograd.BaseGraph import Graph
from autograd.utils import buildgraph
from autograd.BaseNode import *

# 超参数
# TODO: You can change the hyperparameters here
# 超参数
lr = 3e-4   # Increased from 1e-5 (better for deeper networks)
wd1 = 1e-4  # Increased from 1e-5
wd2 = 1e-4  # Increased from 1e-5
batchsize = 256  # Increased from 128 (better GPU utilization)

def buildGraph(Y):
    """
    建图
    @param Y: n 样本的label
    @return: Graph类的实例, 建好的图
    """
    # TODO: YOUR CODE HERE
    nodes = [
        Linear(mnist.num_feat, 512),
        BatchNorm(512),
        relu(),
        Linear(512, 256),
        relu(),
        Linear(256, 128),
        relu(), 
        Linear(128, mnist.num_class),
        LogSoftmax(),
        NLLLoss(Y)
    ]
    return Graph(nodes)

