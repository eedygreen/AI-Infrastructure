# Task: Generative Model Architecture

## Goal
The goal of this task is to implement the cGAN model for generating synthetic handwritten characters.


## Context
file: `model/cgan.py`, `model/diffusion.py`,


## Requirements
1. Generator(G):
   - Implement the conditioning logic in G forward pass. 
   - `model/cgan.py` contains a Generator that successfully concatenates the latent vector z with a class embedding.

2. Discriminator(D):
  - Implement the conditioning logic in D forward pass.
  - `model/cgan.py` contains a `Discriminator` that integrates the class label with the image input tensor.

3. `model/diffusion.py` implements a ConditionalUNet that utilizes both a time-step embedding and a class label embedding.
The architecture includes skip connections between the contracting (down) and expansive (up) paths.
  - timestep_embedding: A function that generates a sinusoidal embedding for the time-step input - converts the diffusion step t into an embedding vector.
  - ResidualBlock: a convolutional block with time + label conditioning and residual connections.
  - ConditionalUNet: The encoder-decoder UNet that predicts noise for a given noisy image, taking a noisy image, time-step, and class label as input and predicting the noise to be removed.


4. Compares the retriever’s top-k results against a list of ground truth relevant documents

## Constraints
- 

## Deliverables
Ensure you these criteria are met:
  - [ ] Generator output uses a Tanh activation to produce 1x28x28 tensors in the [-1, 1] range

  - [ ] The Diffusion (ConditionalUNet)model correctly outputs a noise prediction tensor of the same shape as the input noisy image.
  - [ ] UNet forward pass: time embedding -> down path -> bottleneck -> up path -> output noise prediction.

## Report back
- After completing the task, report back with the following:
  - The Generator and Discriminator architectures.
  - The ConditionalUNet architecture.
  - Any questions or considerations for designing the neural network.