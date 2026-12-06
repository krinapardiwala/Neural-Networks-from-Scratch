# Neural Networks from Scratch

Neural networks built from the ground up in Python and PyTorch, with a focus on understanding what happens under the hood: gradients, initialization, normalization, and architecture.

## Contents

**Neural Network From Scratch on MNIST Handwritten Digit Classification**
Demonstrates how to build and train a 2-layer Neural Network from scratch using only numpy and pandas (no high-level deep learning frameworks like TensorFlow or PyTorch) to classify handwritten digits from the MNIST dataset.

**PyTorch Neural Network Classification & Regression From Scratch**
Demonstrates how to build, train, and evaluate various neural network architectures using PyTorch. 
Core Contents:
Binary Classification with non-linear activation functions (make_circles dataset).
Linear Regression (nn.Sequential on synthetic linear data).
Multi-class Classification (make_blobs dataset with Softmax).
Binary Classification (make_moons dataset with ReLU).

**makemore Part 1: Bigram**
Character-level language model using counting and a single-layer neural network, trained with negative log likelihood loss.

**makemore Part 2: MLP**
Embeddings, hidden layers, train/dev/test splits, and learning rate tuning.

**makemore Part 3: Activations, Gradients and BatchNorm**
Weight initialization, activation and gradient statistics, and how Batch Normalization stabilizes training.

**makemore Part 4: Backprop**
Manual backpropagation through every layer without using `loss.backward()`.

**makemore Part 5: WaveNet**
A hierarchical, tree-like architecture, built with custom PyTorch-style modules (`Linear`, `BatchNorm1d`, `Flatten`, `Sequential`).
