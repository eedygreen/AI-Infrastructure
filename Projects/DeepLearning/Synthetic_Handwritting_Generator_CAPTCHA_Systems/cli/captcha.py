"""
One entry point for all the command-line tools: the `captcha` command.

After `pip install .` (or `pip install -e .`) you can type `captcha <tool>` instead of
`python -m cli.<tool>`. The options of each tool are unchanged; add --help after the tool name
to see them.

  captcha generate 4827          draw a handwritten CAPTCHA image for a 4-digit code
  captcha train-cgan             train the cGAN
  captcha train-diffusion        train the diffusion model with the cosine noise schedule
  captcha analyze-cgan           check whether the cGAN's output depends on its random noise
  captcha evaluate-diffusion     compute diffusion FID for noise schedules or sampling steps

Without installing, run it from the project root:

    python -m cli.captcha generate 4827 --out my_captcha.png
"""

import argparse
import importlib

TOOLS = {
    "generate": ("cli.generate_captcha", "draw a handwritten CAPTCHA image for a code"),
    "train-cgan": ("cli.cgan_training_cli", "train the cGAN"),
    "train-diffusion": ("cli.run_cosine_training", "train the diffusion model (cosine schedule)"),
    "analyze-cgan": ("cli.analyze_cgan_z_sensitivity", "check the cGAN's sensitivity to its noise"),
    "evaluate-diffusion": ("cli.evaluate_diffusion_variants", "diffusion FID for schedules or steps"),
}


def build_parser():
    lines = "\n".join(f"  {name:<20}{desc}" for name, (_, desc) in TOOLS.items())
    parser = argparse.ArgumentParser(
        prog="captcha",
        description="Handwritten CAPTCHA tools. Run 'captcha <tool> --help' for a tool's options.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"tools:\n{lines}",
    )
    parser.add_argument("tool", choices=list(TOOLS), metavar="tool", help="one of: " + ", ".join(TOOLS))
    parser.add_argument("args", nargs=argparse.REMAINDER, help="options passed to the tool")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    module = importlib.import_module(TOOLS[args.tool][0])
    return module.main(args.args)


if __name__ == "__main__":
    raise SystemExit(main())
