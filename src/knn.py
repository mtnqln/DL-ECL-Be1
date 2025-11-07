"""
    Martin Quilichini
    Result is 36% accuracy on cifar-10 test dataset
"""

from typing import Union
import numpy as np
from numpy import typing as npt
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from read_cifar import split_dataset,read_cifar

def distance_matrix(Xtest:np.ndarray,Xtrain:np.ndarray)->np.ndarray:
    """
    Distance matrix using Euclidean distance : 
    D[i,j]2=∥Xtest[i]-Xtrain[j]∥2

    Using this : 
    ∥a-b∥2=∥a∥2+∥b∥2-2a⋅b
    """
    Asquared = np.sum(Xtest.astype(np.float32)**2,axis=1).reshape(-1,1) # for broadcasting
    Bsquared = np.sum(Xtrain.astype(np.float32)**2,axis=1).reshape(1,-1) # for broadcasting ( addition )
    AB = Xtest@Xtrain.T
    D2 = Asquared + Bsquared - 2*AB
    # To avoid floating point rounding issues
    dist:np.ndarray = np.sqrt(np.maximum(D2,0.0)) # numpy can add (M,1) and (1,N) vectors, it produces a (M,N) matrice

    return dist

def knn_predict(dists:npt.NDArray[np.floating],labels_train:np.ndarray,k:int)->npt.NDArray[np.floating]:

    index_sorted_array:np.ndarray = np.argsort(dists,axis=1)

    k_nearest:np.ndarray = index_sorted_array[:,:k]
    k_nearest_labels:np.ndarray = labels_train[k_nearest]

    final_labels:list[int] = []

    for labels in k_nearest_labels:
        buff:dict[int,int] = {}
        for label in labels:
            buff[label] = buff.get(label, 0) + 1 # put 1 if label doesnt exist, else increment it 
        max_k = max(buff,key= lambda k: buff[k]) # iterable and function to maximise with the iterable
        final_labels.append(max_k)

    return np.array(final_labels)

def evaluate_knn(dist_matrix:Union[np.ndarray,None],data_train:np.ndarray,labels_train:np.ndarray,data_test:np.ndarray,labels_test:np.ndarray,k:int)->np.float32:
    # return the accuracy with : Accuracy = Number of correct predictions​ / Total number of predictions 
    
    # To avoid useless recompute
    if dist_matrix is None :
        dist = distance_matrix(data_test,data_train)
    else:
        dist = dist_matrix

    predictions = knn_predict(dists=dist,labels_train=labels_train,k=k)
    # Calculate accuracy : 
    correct_predictions = 0
    total_prediction:int = predictions.shape[0]
    for index,prediction in enumerate(predictions):
        if prediction == labels_test[index]:
            correct_predictions+=1
    accuracy = np.float32(correct_predictions/total_prediction)
    print(f"For k={k}, knn accuracy on test dataset is : {accuracy}")
    return accuracy


# To run in main : 
def run_knn():
    data,labels = read_cifar("data/cifar-10-batches-py")
    data_train,labels_train,data_test,labels_test = split_dataset(data,labels,0.9)
    k_list = list(range(1,21))
    result:list[np.float32] = []
    dist_matrix = distance_matrix(Xtest=data_test,Xtrain=data_train)
    for k in k_list:
        print(f"Computing for k={k}")
        result.append(evaluate_knn(dist_matrix=dist_matrix,
                                   data_train=data_train,
                                   labels_train=labels_train,
                                   data_test=data_test,
                                   labels_test=labels_test,
                                   k=k))

    fig:Figure
    ax:Axes
    fig, ax = plt.subplots() # type: ignore
    ax.plot(k_list,result) # type: ignore
    ax.set_xlabel("Number of neighbor") # type: ignore
    ax.set_ylabel("Accuracy") # type: ignore
    fig.savefig("results/knn.png") # type: ignore

if __name__ == "__main__":
    run_knn()

