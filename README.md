# EXPERIMENT NO. 3

<h3>ENTER YOUR NAME: P KEERTHANA</h3>
<h3>ENTER YOUR REGISTER NO.: 212225230138</h3>
<h3>EX. NO.: 3</h3>
<h3>DATE: 18-11-2026</h3>

<h2 align="center">Implementation of MLP for a Non-Linearly Separable Data</h2>

### Aim:

To implement a Multilayer Perceptron (MLP) for classification of non-linearly separable data using Python.

### Theory:

Exclusive OR (XOR) is a logical operation that produces TRUE (1) when the two inputs are different and FALSE (0) when the two inputs are the same.

The truth table for the XOR gate is given below:

**XOR Truth Table**

<p align="center">
  <img src="https://user-images.githubusercontent.com/112920679/195774720-35c2ed9d-d484-4485-b608-d809931a28f5.gif" width="400">
</p>

XOR is a classification problem because it produces two distinct binary outputs (0 and 1). If we plot the inputs against their corresponding outputs, we can observe that the data points cannot be separated using a single straight line.

<p align="center">
  <img src="https://user-images.githubusercontent.com/112920679/195774898-b0c5886b-3d58-4377-b52f-73148a3fe54d.gif" width="400">
</p>

To separate the two outputs, more than one decision boundary is required.

<p align="center">
  <img src="https://user-images.githubusercontent.com/112920679/195775012-74683270-561b-4a3a-ac62-cf5ddfcf49ca.gif" width="400">
</p>

A single-layer perceptron cannot solve the XOR problem because it is not linearly separable. This limitation led to the development of hidden layers in Artificial Neural Networks.

The solution to the XOR problem lies in the use of a Multilayer Perceptron (MLP). An MLP consists of an input layer, one or more hidden layers, and an output layer.

<p align="center">
  <img src="https://user-images.githubusercontent.com/112920679/195775183-1f64fe3d-a60e-4998-b4f5-abce9534689d.gif" width="500">
</p>

The hidden layers perform additional processing on the inputs using weights, biases, and activation functions. The sigmoid activation function introduces non-linearity into the network.

MLP is a feed-forward Artificial Neural Network in which information flows from the input layer to the output layer. It uses the backpropagation algorithm to calculate errors and update weights during training.

Thus, MLP can efficiently solve the XOR classification problem by learning non-linear decision boundaries.

### Algorithm:

**Step 1:** Initialize the input patterns for the XOR gate.

**Step 2:** Initialize the desired output of the XOR gate.

**Step 3:** Initialize the weights for the MLP with two hidden neurons and one output neuron.

**Step 4:** Repeat the iterations until the loss becomes minimum.

- Compute the output using forward propagation.
- Calculate the error between predicted and desired outputs.
- Compute the changes in weights using the backpropagation algorithm.
- Update the weights using the gradient descent rule.
- Append the loss values to a list.

**Step 5:** Test the trained network using the XOR input patterns.

### Program:

```python
import numpy as np
import matplotlib.pyplot as plt

# Input patterns for XOR Gate
x = np.array([[0, 0, 1, 1],
              [0, 1, 0, 1]])

# Desired output
y = np.array([[0, 1, 1, 0]])

# Number of neurons
n_x = 2
n_y = 1
n_h = 2

# Number of training examples
m = x.shape[1]

# Learning rate
lr = 0.1

# Initialize weights
np.random.seed(2)

w1 = np.random.rand(n_h, n_x)
w2 = np.random.rand(n_y, n_h)

# Initialize losses
losses = []

# Sigmoid activation function
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# Forward propagation
def forward_prop(w1, w2, x):
    z1 = np.dot(w1, x)
    a1 = sigmoid(z1)

    z2 = np.dot(w2, a1)
    a2 = sigmoid(z2)

    return z1, a1, z2, a2

# Backward propagation
def back_prop(m, w1, w2, z1, a1, z2, a2, x, y):

    dz2 = a2 - y
    dw2 = np.dot(dz2, a1.T) / m

    dz1 = np.dot(w2.T, dz2) * a1 * (1 - a1)
    dw1 = np.dot(dz1, x.T) / m

    return dw2, dw1

# Training the MLP
iterations = 10000

for i in range(iterations):

    # Forward propagation
    z1, a1, z2, a2 = forward_prop(w1, w2, x)

    # Calculate loss
    loss = -(1/m) * np.sum(
        y * np.log(a2 + 1e-8) +
        (1-y) * np.log(1-a2 + 1e-8)
    )

    losses.append(loss)

    # Backpropagation
    dw2, dw1 = back_prop(
        m, w1, w2, z1, a1, z2, a2, x, y
    )

    # Update weights
    w2 = w2 - lr * dw2
    w1 = w1 - lr * dw1

# Plot loss graph
plt.plot(losses)
plt.xlabel("EPOCHS")
plt.ylabel("Loss Value")
plt.title("MLP Training Loss")
plt.show()

# Prediction function
def predict(w1, w2, input_data):

    z1, a1, z2, a2 = forward_prop(
        w1, w2, input_data
    )

    output = (a2 >= 0.5).astype(int)

    print(input_data.flatten(), output.item())

# Test XOR patterns
print("Input       Output")

test = np.array([[0], [0]])
predict(w1, w2, test)

test = np.array([[0], [1]])
predict(w1, w2, test)

test = np.array([[1], [0]])
predict(w1, w2, test)

test = np.array([[1], [1]])
predict(w1, w2, test)
```

### Output:

**Loss Graph:**

The loss graph shows how the error decreases during the training process.

**XOR Classification Output:**

```text
Input       Output
[0 0]       0
[0 1]       1
[1 0]       1
[1 1]       0
```

<p align="center">
  <img src="https://github.com/user-attachments/assets/dd46f1e9-824f-4ac6-bf0e-13e35d545bd0" width="700">
</p>

### Result:

Thus, the XOR classification problem was successfully implemented and solved using a Multilayer Perceptron (MLP) in Python.
