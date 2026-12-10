# Neural Network Backpropagation from Scratch

## Overview
This project implements the backward pass of a small neural network in NumPy, without any automatic differentiation library. Each gradient is derived by hand, coded, and checked against numerical gradients.

## Network
A two-layer regression network: an affine layer, a ReLU activation, an affine output layer, and a mean squared error loss.

## What is covered
- Gradient of the loss with respect to the predictions
- Backward step for the output layer (gradients for the hidden activations, output weights and bias)
- Backward step for ReLU (gradient passes only where the input is positive)
- Backward step for the input layer (gradients for the weights, bias and inputs, with the bias gradient summed over the batch)
- A full forward and backward pass that returns the loss and the gradients for all parameters
- A short write-up on why reverse-mode differentiation suits a scalar loss, and why the order of the Jacobians reverses

## Verification
Every backward step, and the full network, is checked against central finite differences. The checks compare analytical and numerical gradients using relative error, and all pass with an error below 2e-5.

## Not included
There is no training loop or optimiser. The project covers computing gradients correctly, not updating weights.

## Technical stack
Python, NumPy, Jupyter Notebook

## Repository contents
- `neural-network-backpropagation.ipynb`: derivations, implementation and gradient checks
- `neural-network-backpropagation-report.pdf`: PDF export of the notebook, including the check outputs
- `README.md`: project documentation

## How to run
1. Install the dependencies: `pip install numpy jupyter`
2. Open `neural-network-backpropagation.ipynb` in Jupyter.
3. Run all cells. Each section ends with a check that prints a "checks passed" message.
