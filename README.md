# Neural Networks from Scratch

Neural networks built from the ground up in Python and PyTorch, with a focus on understanding what happens under the hood: gradients, initialization, normalization, and architecture.

## Contents

### Neural Network from Scratch on MNIST Handwritten Digit Classification

Demonstrates how to build and train a 2-layer neural network from scratch using only NumPy and pandas (no high-level deep learning frameworks like TensorFlow or PyTorch) to classify handwritten digits from the MNIST dataset.

### PyTorch Neural Network Classification and Regression from Scratch

Demonstrates how to build, train, and evaluate various neural network architectures using PyTorch.

**Core contents:**

- Binary classification with non-linear activation functions (`make_circles` dataset)
- Linear regression (`nn.Sequential` on synthetic linear data)
- Multi-class classification (`make_blobs` dataset with Softmax)
- Binary classification (`make_moons` dataset with ReLU)

### makemore Part 1: Bigram

Character-level language model using counting and a single-layer neural network, trained with negative log likelihood loss.

### makemore Part 2: MLP

Embeddings, hidden layers, train/dev/test splits, and learning rate tuning.

### makemore Part 3: Activations, Gradients and BatchNorm

Weight initialization, activation and gradient statistics, and how Batch Normalization stabilizes training.

### makemore Part 4: Backprop

Manual backpropagation through every layer without using `loss.backward()`.

### makemore Part 5: WaveNet

A hierarchical, tree-like architecture, built with custom PyTorch-style modules (`Linear`, `BatchNorm1d`, `Flatten`, `Sequential`).
