"""Checks that every command-line tool in cli/ loads and describes its options (nothing is trained)."""

import importlib

import pytest

TOOLS = [
    "cli.cgan_training_cli",
    "cli.run_cosine_training",
    "cli.analyze_cgan_z_sensitivity",
    "cli.generate_captcha",
    "cli.evaluate_diffusion_variants",
]


@pytest.mark.parametrize("module", TOOLS)
def test_help_exits_cleanly_and_documents_options(module, capsys):
    mod = importlib.import_module(module)
    with pytest.raises(SystemExit) as exit_info:
        mod.main(["--help"])
    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    assert "usage:" in out and "--" in out


@pytest.mark.parametrize("module", TOOLS)
def test_module_has_a_user_facing_description(module):
    doc = importlib.import_module(module).__doc__
    assert doc and "python -m cli." in doc


def test_training_defaults_match_the_notebooks():
    from cli.cgan_training_cli import build_parser as cgan
    from cli.run_cosine_training import build_parser as cosine

    a, b = cgan().parse_args([]), cosine().parse_args([])
    assert (a.epochs, a.batch_size, a.lr, a.diversity_weight) == (50, 128, 0.0002, 1.0)
    assert (b.epochs, b.timesteps, b.batch_size, b.lr) == (10, 200, 128, 1e-4)


def test_captcha_rejects_a_bad_code():
    from cli.generate_captcha import main

    with pytest.raises(SystemExit) as exit_info:
        main(["12a4"])
    assert exit_info.value.code == 2


def test_captcha_entry_point_dispatches_and_lists_tools(capsys):
    from cli import captcha

    with pytest.raises(SystemExit) as e:
        captcha.main(["--help"])
    assert e.value.code == 0
    assert "generate" in capsys.readouterr().out
    with pytest.raises(SystemExit) as e:
        captcha.main(["generate", "--help"])
    assert e.value.code == 0
    with pytest.raises(SystemExit) as e:
        captcha.main(["nonsense"])
    assert e.value.code == 2
