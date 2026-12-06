# Task: Generative Model Training

## Goal
The goal is to complete the training functions of the cGAN and diffusion models.

## Context
file: `training/train_cgan.py`, `training/train_diffusion.py`


## Requirements
1. cGAN model training:
   - Complete the Generator update step (Sample noise/labels, generate images, compute loss, backpropagate, update weights)
   - Complete the Discriminator update step (Sample real images/labels, compute real/fake loss, avagerage, backpropagate, update weights)
   - Add Checkpoints for saving the trained models.

2. Diffusion model training:
   `linear_beta_schedule`: build a simple noise schedule.
  - `sample_images`: implement the reverse diffusion process to generate images from noise.
  - `train_diffusion`: trains the diffusion model via noise prediction. Implement forward diffusion (add noise) and the MSE noise-prediction training step.


## Constraints
- The Generator concatenates the latent vector z with a class embedding to produce synthetic images.
- The Discriminator integrates the class label with the image input tensor to determine if the image is real or fake.
- The cGAN model should be trained for a specified number of epochs, with the ability to save checkpoints at regular intervals.
- The ConditionalUNet architecture utilizes both a time-step embedding and a class label embedding.
- The diffusion architecture includes skip connections between the contracting (down) and expansive (up) paths.
- Ensure that the diffusion model correctly output a noise prediction tensor of the same shape as the input noisy images.

## Deliverables
- [x] **Generator** output uses a Tanh activation to produce 1x28x28 tensors in the [-1, 1] range.
- [x] **Discriminator** correctly classifies real and fake images.
- [x] **cGAN** model trains for the specified number of epochs with checkpoint saving.
- [x] **Diffusion** model correctly outputs noise prediction tensors of the same shape as input noisy images.

## Report back
- After completing the task, report back with the following:
  - The Generator output uses a Tanh activation to produce 1x28x28 tensors in the [-1, 1] range.
  - The diffusion model correctly outputs a noise prediction tensor of the same shape as the input noisy image.
  - Any questions or considerations for improving the retrieval performance.
