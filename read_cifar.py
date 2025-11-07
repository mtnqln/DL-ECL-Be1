import numpy as np
import pickle
import numpy.typing as npt
from typing import TypeAlias
# from typing import Tuple

def unpickle(file:str)->dict[str,np.ndarray]:
    # return data, a 10000 x 3072 numpy array of uints8
    # return labels, a list of 10000 numbers from range 0-9
    with open(file, 'rb') as fo:
        batch: dict[str,np.ndarray] = pickle.load(fo, encoding='latin1')
    return batch

def read_cifar_batch(batch_path: str)->tuple[npt.NDArray[np.float32],npt.NDArray[np.int64]]:
    batch = unpickle(batch_path)
    new_data:np.ndarray = batch['data'].astype(np.float32)
    new_label:np.ndarray = np.array(batch['labels']).astype(np.int64)
    return new_data,new_label

def read_cifar(data_folder: str)->tuple[npt.NDArray[np.float32],npt.NDArray[np.int64]]:
    batches:list[tuple[npt.NDArray[np.float32],npt.NDArray[np.int64]]]= []
    for i in range(1,6):
        # print(f"Index : {i}")
        batch = read_cifar_batch(batch_path=data_folder+f"/data_batch_{i}")
        batches.append(batch)
    test_batch = read_cifar_batch(batch_path=data_folder+"/test_batch")

    data = np.concatenate([*(batch[0] for batch in batches),test_batch[0]])
    labels = np.concatenate([*(batch[1] for batch in batches),test_batch[1]])

    return data,labels

SplitDataset : TypeAlias = tuple[npt.NDArray[np.float32],npt.NDArray[np.int64],npt.NDArray[np.float32],npt.NDArray[np.int64]]
def split_dataset(data:npt.NDArray[np.float32],labels:npt.NDArray[np.int64],split:float)->SplitDataset:
    index = list(range(data.shape[0]))
    shuffled_data = np.array([ data[i] for i in index ])
    shuffled_labels = np.array([labels[i] for i in index])

    split_index = int(data.shape[0] * split)

    data_train = shuffled_data[:split_index]
    data_test = shuffled_data[split_index:]

    labels_train = shuffled_labels[:split_index]
    labels_test = shuffled_labels[split_index:]

    return data_train,labels_train,data_test,labels_test

if __name__ == "__main__":
    print(read_cifar("data/cifar-10-batches-py"))
