import numpy as np
import mnist
from autograd.BaseGraph import Graph
from autograd.BaseNode import *
import pickle
from scipy.ndimage import rotate, gaussian_filter

def build_pacman_model(Y):
    """Optimal model for Pacman vision"""
    nodes = [
        RobustVisionEnhancer(),
        
        Linear(mnist.num_feat, 512),
        BatchNorm(512),
        relu(),
        
        Linear(512, 256),
        BatchNorm(256),
        relu(),
        
        Linear(256, mnist.num_class),
        LogSoftmax(),
        NLLLoss(Y)
    ]
    return Graph(nodes)

def train():
    # Load all available data
    X = np.concatenate([mnist.trn_X, mnist.val_X])
    Y = np.concatenate([mnist.trn_Y, mnist.val_Y])
    
    model = build_pacman_model(np.zeros(256, dtype=np.int64))
    
    # Training loop
    for epoch in range(25):
        indices = np.random.permutation(len(X))
        for i in range(0, len(X), 256):
            X_batch = X[indices[i:i+256]]
            Y_batch = Y[indices[i:i+256]]
            
            # Simple augmentation
            for j in range(len(X_batch)):
                if np.random.rand() > 0.5:
                    angle = np.random.uniform(-10, 10)
                    X_batch[j] = rotate(
                        X_batch[j].reshape(28,28), 
                        angle, 
                        reshape=False, 
                        mode='reflect'
                    ).flatten()
            
            model[-1].y = Y_batch
            model.flush()
            model.forward(X_batch)
            model.backward()
            model.optimstep(1e-3, 0, 1e-5)
    
    with open("autograd/YourModel.pkl", "wb") as f:
        pickle.dump(model, f)

if __name__ == "__main__":
    train()