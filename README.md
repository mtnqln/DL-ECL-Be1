# Image classification

## Installation

You can use *pip* or *uv* as package manager.

You can install uv [here][https://docs.astral.sh/uv/getting-started/installation/]
Then : 
- create your virtual environnement with `uv venv` and start it
- install the packages with `uv sync`


## Description

This project implements two fundamental machine learning models for **image classification on CIFAR-10**:
a **Multilayer Perceptron (MLP)** built entirely with **NumPy**, and a **K-Nearest Neighbors (KNN)** baseline for comparison.

The MLP is trained using gradient descent with explicit forward and backward passes, softmax activation, and cross-entropy loss.
The KNN provides a simple, non-parametric reference point to highlight the benefits of learned representations.

Accuracy results are : 
- 36% accuracy for the knn on cifar-10 test dataset
- 38% at epoch 100 for the mlp on cifar-10 test dataset


## Usage

1. **Prepare the dataset**
   Download and extract [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) into `data/cifar-10-batches-py/`.

2. **Run the MLP**

   ```bash
   python -m src.mlp
   ```

   Trains a NumPy-based neural network and saves an accuracy plot to `results/mlp.png`.

3. **Run the KNN baseline**

   ```bash
   python -m src.knn.py
   ```

   Evaluates a simple nearest-neighbor classifier for comparison.

4. **Example output**
  knn : 
   ```
   For k=1, knn accuracy on test dataset is : 0.3608333468437195
   ```
  mlp : 
  ```
  ### 
  On epoch 2 Training loss is : 2.3076594744772283
  On epoch 2 Accuracy is : 0.15731481481481482
  ```

You can adjust parameters such as hidden layer size (`d_h`), learning rate, or number of epochs directly in the `run_mlp_training()` function.

## More

### Knn

### Artificial Neural Network

**T** means transpose, I use vectors as columns for example Z(2) is in $\mathbb{R}^{m,1}$. 

**Question 2:**
dC/dA(2) = 2/Nout * ( A(2) - Y )

**Question 3:**
dC/dZ(2) = dC/dA(2) * dA(2)/dZ(2) = 2/Nout . (A(2) - Y ) . A(2) . (1-A(2)) with . hadamar product

**Question 4:**
dC/dW(2) = dC/dA(2) * dA(2)/dZ(2) * dZ(2)/dW(2) = 2/Nout . (A(2) - Y ) . A(2) . (1-A(2)) * dZ(2)/dW(2)
= A(1)T * 2/Nout . (A(2) - Y ) . A(2) . (1-A(2))
= dC/dZ(2) * dZ(2)/dW(2) = A(1)T * dC/dZ(2)

**Question 5:**
dC/dB(2) = dC/dZ(2) * dZ(2)/dB(2) = dC/dZ(2) because dZ(2)/dB(2) = Id

**Question 6:**
dC/dA(1) = dC/dZ(2) * dZ(2)/dA(1) = dC/dZ(2) * (W(2))T 

**Question 7:**
dC/dZ(1) = dC/dA(1) * dA(1)/dZ(1) = dC/dA(1) . A(1) . (1-A(1))

**Question 8:**
dC/dW(1) = dC/dZ(1) * dZ(1)/dW(1) = A(0)T * dC/dZ(1) 

**Question 9:**
dC/dB(1) = dC/dZ(1) * dZ(1)/dB(1) = dC/dZ(1) because dZ(1)/dB(1) = Id

### Issues

For the ANN part, I encounterd an overflow error for both softmax and sigmoid functions. 
**Softmax**
To fix the softmax function I substract by the max term of each row and then do the softmax function, it prevents big number to create overflows when passing to exp. It has no consequences on the result since both the numerator and denominator have that that part in common so it compensates.
**Sigmoid**
I looked up on internet and it turns out that the mathematical implementation of the sigmoid is not the same as the numerical one to prevent overflow from appearing.


**Training loss and accuracy stagnates**
I had a stagnating training loss and accuracy, for example : 
```
 ### 
 On epoch 11 Training loss is : 6.217051714852641
On epoch 11 Accuracy is : 0.1
W2 shape : (64, 10)
gradient z2 shape : (54000, 10)
pred shape : (54000, 10)

 ### 
 On epoch 12 Training loss is : 6.218586789350135
On epoch 12 Accuracy is : 0.09977777777777778
W2 shape : (64, 10)
gradient z2 shape : (54000, 10)
pred shape : (54000, 10)

```
So I noticed a few problems in my code : 
- weight initalisation is bad, I switched for Xavier init to avoid vanishing or exploding gradient.
- BCE loss is not suited for multi class classification, I  switched to categorical cross-entropy loss
- I averaged the gradients to match the mean loss
- I normalized inputs

Then I reran it, and I noticed that normalized inputs is important but without it I still still the loss going down and accuracy going up even if not as fast as with it. Without Xavier initialisation the model learns way slower ( accuracy is ~13 at epoch 30 instead of epoch 12 with it )

Optional : 
- maybe I should use mini batch to avoid computing gradient on the entier dataset


### Tests
You can run tests using pytest by typing `pytest` in your shell from the root of the project. 
All units tests are placed in `tests/unit/.`

To render latex in markdown : 
<script
  src="https://cdn.mathjax.org/mathjax/latest/MathJax.js?config=TeX-AMS-MML_HTMLorMML"
  type="text/javascript">
</script>