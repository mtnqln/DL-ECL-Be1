"""
    MLP classifier
    See README for td questions
    Result is 38% accuracy on cifar-10 test dataset after 100 epochs
"""

import numpy as np
from collections.abc import Callable
from read_cifar import read_cifar, split_dataset
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

def sigmoid(z):
    # numerically stable sigmoid
    z = np.clip(z, -500, 500)
    return np.where(
        z >= 0,
        1 / (1 + np.exp(-z)),
        np.exp(z) / (1 + np.exp(z))
    )

def forward_pass(w1:np.ndarray,
                  b1:np.ndarray,
                  w2:np.ndarray,
                  b2:np.ndarray,
                  data:np.ndarray,
                  last_activation: Callable | None = None)->np.ndarray:
    a0 = data # the data are the input of the first layer
    z1 = np.matmul(a0, w1) + b1  # input of the hidden layer
    a1 = sigmoid(z=z1)  # output of the hidden layer (sigmoid activation function)
    z2 = np.matmul(a1, w2) + b2  # input of the output layer
    
    if last_activation:
        return last_activation(z2) # either sigmoid or softmax
    
    return z2

def learn_one_mse(w1:np.ndarray,
                  b1:np.ndarray,
                  w2:np.ndarray,
                  b2:np.ndarray,
                  data:np.ndarray,
                  targets:np.ndarray,
                  learning_rate:float)->tuple[np.ndarray,np.ndarray,np.ndarray,np.ndarray,float]:
    d_out = targets.shape[-1]

    # forward pass
    a0 = data # the data are the input of the first layer
    z1 = np.matmul(a0, w1) + b1  # input of the hidden layer
    a1 = 1 / (1 + np.exp(-z1))  # output of the hidden layer (sigmoid activation function)
    z2 = np.matmul(a1, w2) + b2  # input of the output layer
    a2 = 1 / (1 + np.exp(-z2))  # output of the output layer (sigmoid activation function)
    predictions = a2  # the predicted values are the outputs of the output layer

    loss = np.mean(np.square(predictions - targets))

    #Computing gradient 
    B = a2.shape[0] # size of the batch
    gradient_z2 = (2/d_out*(a2-targets)*a2*(1-a2))/B
    gradient_z1 = w2.T@gradient_z2*a1*(1-a1)
    gradient_b2 =   np.sum(gradient_z2, axis=0, keepdims=True)   # (1, d_out) / to avoid broadcasting
    gradient_w2 = gradient_z2@a1.T
    gradient_b1 =   np.sum(gradient_z1, axis=0, keepdims=True)   # (1, d_out) / to avoid broadcasting
    gradient_w1 = gradient_z1@a0.T

    #backward pass
    b2 = b2 - learning_rate * gradient_b2
    w2 = w2 - learning_rate * gradient_w2
    b1 = b1 - learning_rate * gradient_b1
    w1 = w1 - learning_rate * gradient_w1

    return (w1,b1,w2,b2,loss)

def one_hot(x:np.ndarray)->np.ndarray:
    classes, inv = np.unique(x, return_inverse=True) # classes, inv is position of the class for each x element
    K = classes.size
    oh = np.eye(K, dtype=int)[inv] # eye is identity matrix of size KxK and eye[inv] returns the right onehot vector for each element of x ( from the position of their classes in inv)
    return oh.reshape(*x.shape, K) # reshape it

def learn_once_cross_entropy(w1:np.ndarray,
                  b1:np.ndarray,
                  w2:np.ndarray,
                  b2:np.ndarray,
                  data:np.ndarray,
                  labels_train:np.ndarray,
                  learning_rate:float)->tuple[np.ndarray,np.ndarray,np.ndarray,np.ndarray,float]:
    
    # forward pass
    a0 = data # the data are the input of the first layer
    z1 = np.matmul(a0, w1) + b1  # input of the hidden layer
    a1 = 1 / (1 + np.exp(-z1))  # output of the hidden layer (sigmoid activation function)
    z2 = np.matmul(a1, w2) + b2  # input of the output layer
    # softmax(zi) = exp(zi)/(sum(exp(zj)))
    z2_stable = z2 - np.max(z2,axis=1,keepdims=True)
    exp_z = np.exp(z2_stable)
    a2 = exp_z/ (np.sum(exp_z,axis=1,keepdims=True))  # output of the output layer (softmax activation function)
    predictions = a2  # the predicted values are the outputs of the output layer

    one_hot_encoded_target = one_hot(labels_train)

    eps = 1e-15
    y_pred = np.clip(predictions, eps, 1 - eps)  # avoid log(0)
    # L(y,y^​)=−[ylog(y^​)+(1−y)log(1−y^​)]
    loss = -np.mean(one_hot_encoded_target * np.log(y_pred) + (1 - one_hot_encoded_target) * np.log(1 - y_pred))

    # gradients
    B = a2.shape[0] # size of the batch
    gradient_z2 = (a2 - one_hot_encoded_target)/B
    gradient_z1 = w2.T@gradient_z2*a1*(1-a1)
    gradient_b2 =   np.sum(gradient_z2, axis=0, keepdims=True)   # (1, d_out) / to avoid broadcasting
    gradient_w2 = gradient_z2@a1.T
    gradient_b1 =   np.sum(gradient_z1, axis=0, keepdims=True)   # (1, d_out) / to avoid broadcasting
    gradient_w1 = gradient_z1@a0.T

    #backward pass
    b2 = b2 - learning_rate * gradient_b2
    w2 = w2 - learning_rate * gradient_w2
    b1 = b1 - learning_rate * gradient_b1
    w1 = w1 - learning_rate * gradient_w1

    return (w1,b1,w2,b2,loss)


def train_mlp(w1:np.ndarray,
                  b1:np.ndarray,
                  w2:np.ndarray,
                  b2:np.ndarray,
                  data_train:np.ndarray,
                  labels_train:np.ndarray,
                  learning_rate:float,
                  num_epoch:int
                  )->tuple[np.ndarray,np.ndarray,np.ndarray,np.ndarray,list[float]]:
    train_accuracies = []
    for i in range(num_epoch):
        # forward pass
        a0 = data_train # the data are the input of the first layer
        z1 = np.matmul(a0, w1) + b1  # input of the hidden layer
        a1 = sigmoid(z=z1)  # output of the hidden layer (sigmoid activation function)
        z2 = np.matmul(a1, w2) + b2  # input of the output layer
        # softmax(zi) = exp(zi)/(sum(exp(zj)))
        #softmax
        z2_stable = z2 - np.max(z2,axis=1,keepdims=True)
        exp_z = np.exp(z2_stable)
        a2 = exp_z/ (np.sum(exp_z,axis=1,keepdims=True))  # output of the output layer (softmax activation function)
        predictions = a2  # the predicted values are the outputs of the output layer

        one_hot_encoded_target = one_hot(labels_train)

        # Loss
        eps = 1e-15
        y_pred = np.clip(predictions, eps, 1 - eps)  # avoid log(0)
        # L(y,y^​)=−[ylog(y^​)+(1−y)log(1−y^​)]
        loss = -np.mean(np.sum(one_hot_encoded_target * np.log(a2 + eps), axis=1))
        print(f"\n ### \n On epoch {i+1} Training loss is : {loss}")
        
        # Accuracy
        accuracy = np.mean(
            np.argmax(y_pred, axis=1) == np.argmax(one_hot_encoded_target, axis=1)
        )
        train_accuracies.append(accuracy)

        print(f"On epoch {i+1} Accuracy is : {accuracy}")

        # gradients
        B = a2.shape[0] # size of the batch
        gradient_z2 = ( a2 - one_hot_encoded_target ) / B # average the gradients to match mean loss
        gradient_z1 = gradient_z2@w2.T*a1*(1-a1) # w2.T@gradient_z2*a1*(1-a1)
        gradient_b2 =   np.sum(gradient_z2, axis=0, keepdims=True)   # (1, d_out) / to avoid broadcasting
        gradient_w2 = a1.T@gradient_z2 #gradient_z2@a1.T
        gradient_b1 = np.sum(gradient_z1, axis=0, keepdims=True)
        gradient_w1 = a0.T@gradient_z1 #gradient_z1@a0.T

        #backward pass
        b2 = b2 - learning_rate * gradient_b2
        w2 = w2 - learning_rate * gradient_w2
        b1 = b1 - learning_rate * gradient_b1
        w1 = w1 - learning_rate * gradient_w1
    return w1,b1,w2,b2,train_accuracies

def test_mlp(w1:np.ndarray,
                  b1:np.ndarray,
                  w2:np.ndarray,
                  b2:np.ndarray,
                  data_test:np.ndarray,
                  labels_test:np.ndarray,
                  )->float:
        
    # forward pass
    z2 = forward_pass(w1=w1,b1=b1,w2=w2,b2=b2,data=data_test)
    # softmax
    z2_stable = z2 - np.max(z2,axis=1,keepdims=True)
    exp_z = np.exp(z2_stable)
    a2 = exp_z / (np.sum(exp_z,axis=1,keepdims=True))  # output of the output layer (softmax activation function)
    predictions = a2  # the predicted values are the outputs of the output layer

    one_hot_encoded_target = one_hot(labels_test)

    # Loss
    eps = 1e-15
    y_pred = np.clip(predictions, eps, 1 - eps)  # avoid log(0)
    # L(y,y^​)=−[ylog(y^​)+(1−y)log(1−y^​)]
    loss = -np.mean(one_hot_encoded_target * np.log(y_pred) + (1 - one_hot_encoded_target) * np.log(1 - y_pred))
    print(f"Test loss is : {loss}")
    
    # Accuracy
    test_accuracy = np.mean(
        np.argmax(y_pred, axis=1) == np.argmax(one_hot_encoded_target, axis=1)
    )
    
    return test_accuracy

def run_mlp_training(data_train:np.ndarray, labels_train:np.ndarray, data_test:np.ndarray, labels_test:np.ndarray,d_h:int,learning_rate:float,num_epoch:int)->tuple[list[float],float]:
    
    d_in = data_train.shape[1]  # input dimension
    d_out = 10 # output dimension (number of neurons of the output layer) / 10 for the 10 classes

    # Random initialization of the network weights and biaises
    w1 = np.random.default_rng().normal(0,np.sqrt(2/(d_in+d_h)),size=(d_in,d_h)) # xavier initialisation
    # w1 = 2 * np.random.rand(d_in, d_h) - 1  # first layer weights
    b1 = np.zeros((1, d_h))  # first layer biaises
    w2 = np.random.default_rng().normal(0,np.sqrt(2/(d_h+d_out)),size=(d_h,d_out)) # xavier initialisation
    # w2 = 2 * np.random.rand(d_h, d_out) - 1  # second layer weights
    b2 = np.zeros((1, d_out))  # second layer biaises

    w1,b1,w2,b2,train_accuracies = train_mlp(w1=w1,b1=b1,w2=w2,b2=b2,data_train=data_train,labels_train=labels_train,learning_rate=learning_rate,num_epoch=num_epoch)

    test_accuracy = test_mlp(w1=w1,b1=b1,w2=w2,b2=b2,data_test=data_test,labels_test=labels_test)

    return train_accuracies,test_accuracy

def run_mlp():
    data,labels = read_cifar("data/cifar-10-batches-py")
    data_train,labels_train,data_test,labels_test = split_dataset(data,labels,0.9)

    # Normalizing data
    X = data_train.astype(np.float32) / 255.0
    mu = X.mean(axis=0, keepdims=True)
    sigma = X.std(axis=0, keepdims=True) + 1e-8
    data_train = (X - mu) / sigma
    data_test  = (data_test.astype(np.float32)/255.0 - mu) / sigma

    train_accuracy,test_accuracy = run_mlp_training(data_train=data_train,
                                                    labels_train=labels_train,
                                                    data_test=data_test,
                                                    labels_test=labels_test,
                                                    d_h=64,
                                                    learning_rate=0.1,
                                                    num_epoch=100
                                                    )

    epoch_number = list(range(1,len(train_accuracy)+1))
    
    fig:Figure
    ax:Axes
    fig, ax = plt.subplots() # type: ignore
    ax.plot(epoch_number,train_accuracy) # type: ignore
    ax.set_xlabel("Number of epochs") # type: ignore
    ax.set_ylabel("Accuracy") # type: ignore
    fig.savefig("results/mlp.png") # type: ignore
    
    


if __name__=="__main__":
    run_mlp()