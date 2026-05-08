## Neuro.ZERO-Sim
#### Author: Brady Dube<br>Course: ECE 598 - Sustainable and Dependable AI Hardware <br> Instructor: Dr. Ayesha Siddique<br> (Assistant Professor, University of Maine)

This project is a PyTorch simulation of [Neuro.ZERO](https://dl.acm.org/doi/10.1145/3356250.3360030), a hardware platform and compile-time tool to allow developers to run DNNs on a dual-MCU setup where an accelerating MCU is used to opportunistically improve speed, accuracy, or provide online training.

### File Heirarchy
- ```extended_inference.ipynb```
  - Main Python notebook file for running the extended inference simulation. Creates baseline models that are trained on MNIST, CIFAR-10, SVHN, and Fashion-MNIST. Extended networks are then created with 5 steps, trained, and their accuracy is evaluated.
- ```baseline_network.py```
  - Class definition of a PyTorch network of LeNet-5 architecture used for Neuro.ZERO
  - Inputs: Input image size, list of dimensions for convolutional layers, list of dimensions for fully connected layers
  - Outputs: PyTorch network
- ```neurozero_network.py```
  - Class definition of an extended PyTorch model that contains extra convolutional filters for each step-up inference step
  - Inputs: Baseline network, number of steps to generate
  - Outputs: PyTorch network

### Required Environment
Python 3.12+ (Tested on Python 3.12.3)

### Running the Code
1) Clone the repository
2) Create and active a Python virtual environment:<br>
```python3 -m venv .venv```<br>
```source .venv/bin/activate```
3) Install required packages:<br>
```pip install -r requirements.txt```
4) Open the Python notebook file:<br>
```jupyter lab extended_inference.ipynb```
5) Execute cells

