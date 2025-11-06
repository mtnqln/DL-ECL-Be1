"""
    MLP classifier

    TD questions : 

    Z(L+1)=W(L+1)A(L)+B(L+1) and A(L+1)=σ(Z(L+1))

        - 2) dC/dA(2) = 2/Nout * ( A(2) - Y )
        - 3) dC/dZ(2) = 2/Nout . (A(2) - Y ) . A(2) . (1-A(2)) with . hadamar product
        - 4) dC/dW(2) = dC/dZ(2) * (A(1))T
        - 5) dC/dB(2) = dC/dZ(2) * dZ(2)/dB(2) = dC/dZ(2) because dZ(2)/dB(2) = Id
        - 6) dC/dA(1) = 
"""

# import numpy as np

N = 30  # number of input data
d_in = 3  # input dimension
d_h = 3  # number of neurons in the hidden layer
d_out = 2  # output dimension (number of neurons of the output layer)

# Random initialization of the network weights and biaises

# Forward pass

# Compute loss (MSE)


if __name__=="__main__":
    pass