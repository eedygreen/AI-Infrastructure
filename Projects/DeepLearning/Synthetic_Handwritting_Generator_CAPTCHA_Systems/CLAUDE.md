# project: [Conditional Generative Models for Handwritten CAPTCHAs ]
Read docs/mission.md and docs/roadmap.md before starting any task in the project to understand the project mission and success criteria.

Read memory/MEMORY.md at the start of every session. It indexes the project memory files in `memory/`.

## Commands
- `python -m pytest tests/`: run the test suite from the project root.

## Rules
1. Only change what the task requires. Do not change unrelated code or files.
2. After every edit, list which blocks of code were changed and why. If you are unsure, ask for clarification before making changes.
3. Run tests after every edit to ensure that the code is still working as expected.
4. Ask me if the task is unclear or if you need more information before proceeding. Do not guess.
5. Read the files in `data_utils`, `model`, `training`, `utils` and `app_logging` before engaging the tasks. The commit before starting any task should reflect the initial state of the source code.
6. Commit every change with a clear and concise commit message that describes what was changed and why.
7. Read the mission and roadmap files to understand the project goals and success criteria before starting any task. `docs/mission.md` contains the project mission and success criteria, while `docs/roadmap.md` contains the project roadmap and implementation phases.

## Structure
- `docs/mission.md`: contains the project mission and success criteria.
- `docs/roadmap.md`: contains the project roadmap and implementation phases.
- `memory/`: contains project memory files; `memory/MEMORY.md` is the index.
- `data_utils/`: contains the dataloader script.
- `model/`: contains the source code for the models.
- `training/`: contains the training scripts for the models.
- `00_data_preparation.ipynb`: unified data preparation notebook.
- `01_cGAN_training.ipynb`: unified cGAN training notebook.
- `02_Diffusion_training.ipynb`: unified Diffusion training notebook.
- `03_evaluation.ipynb`: unified evaluation notebook.
- `tasks/`: contains the implementation tasks for the project.
- `app_logging/`: logging utilities - A singleton logger.
- `utils/`: contains utility functions for the project.
- `cli/`: command-line tools for use without the notebooks (cGAN training, cosine diffusion training, cGAN noise analysis, CAPTCHA generation, diffusion FID experiments). Run `captcha <tool> --help` after `pip install -e .`, or `python -m cli.<tool> --help` from the project root.
