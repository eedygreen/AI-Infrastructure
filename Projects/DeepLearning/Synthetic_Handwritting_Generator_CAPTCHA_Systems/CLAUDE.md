# project: [Conditional Generative Models for Handwritten CAPTCHAs ]
Read docs/mission.md and docs/roadmap.md before starting any task in the project to understand the project mission and success criteria.

## Commands
- 

## Rules
1. Only change what the task requires. Do not change unrelated code or files.
2. After every edit, list which blocks of code were changed and why. If you are unsure, ask for clarification before making changes.
3. Run tests after every edit to ensure that the code is still working as expected.
4. Ask me if the task is unclear or if you need more information before proceeding. Do not guess.
5. Read the files in `src` before engaging the tasks. The commit before starting any task should reflect the initial state of the source code.
6. Commit every change with a clear and concise commit message that describes what was changed and why.

## Structure
- `docs/mission.md`: contains the project mission and success criteria.
- `docs/roadmap.md`: contains the project roadmap and implementation phases.
- `data_utils/`: contains the dataloader script.
- `model/`: contains the source code for the models.
- `00_data_preparation.ipynb`: unified data preparation notebook.
- `01_cGAN_training.ipynb`: unified cGAN training notebook.
- `02_Diffusion_training.ipynb`: unified Diffusion training notebook.
- `03_evaluation.ipynb`: unified evaluation notebook.
- `tasks/`: contains the implementation tasks for the project.
- `logging/`: logging utilities - A singleton logger.
