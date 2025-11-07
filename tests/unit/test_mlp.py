from src.mlp import one_hot
import numpy as np

def test_one_hot():
    labels = np.array([1,2,0,2])

    result = one_hot(labels)

    expected = np.array([[0,1,0],[0,0,1],[1,0,0],[0,0,1]])

    np.testing.assert_equal(result,expected)

