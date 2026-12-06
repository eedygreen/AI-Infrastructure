# Mission

Build: a conditional generative models to create realistic synthetic handwritten digits for CAPTCHA-style human verification
- The Frechet Inception Distance (FID) - measures realism and diversity
- Downstream classifier accuracy - how useful the synthetic data is for training a classifier

For: 
- Security department (Catching and stopping DDOS Bots).
- Applications login pages (Preventing automated login attempts).

Success means: 
- Discriminator: training loss is low and achieves a ~0.5 training loss for discriminator. A high training loss ~1.0 means overconfidence (bad for the model).
- Generator: a consistent decrease in loss over time. 
- Diffusion models: the loss curve shows exponential decrease in training loss over time, indicating improved performance.
