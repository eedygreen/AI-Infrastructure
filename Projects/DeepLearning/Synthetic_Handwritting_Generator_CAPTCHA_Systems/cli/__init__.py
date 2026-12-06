"""
Command-line tools for the CAPTCHA project, for use without the notebooks.

Run them from the project root with `python -m cli.<tool> --help`, or after `pip install -e .`
with the shorter `captcha <name> --help` (see cli.captcha for the names):

    cli.cgan_training_cli             train the cGAN
    cli.run_cosine_training           train the diffusion model with the cosine noise schedule
    cli.analyze_cgan_z_sensitivity    check whether the cGAN responds to its random noise
    cli.generate_captcha              draw a multi-digit CAPTCHA image
    cli.evaluate_diffusion_variants   compare diffusion FID across noise schedules and sampling steps
"""
