import numpy as np
from src.knn import distance_matrix

def test_distance_matrix():
    Xtest = np.array([[0, 0], [1, 1]])
    Xtrain = np.array([[0, 0], [1, 0]])
    expected = np.array([
        [0.0, 1.0],
        [np.sqrt(2), 1.0]
    ])
    result = distance_matrix(Xtest, Xtrain)
    assert np.allclose(result, expected, atol=1e-6)
