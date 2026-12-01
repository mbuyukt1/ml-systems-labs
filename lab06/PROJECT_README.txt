LAB 6 PROJECT FILES — MIRAY BUYUKTEPE (73681)
Project: MNIST Handwritten Digit Recognition

This ZIP is the project implementation, not a written report.

SETUP
  python -m pip install -r requirements.txt

RUN EVERYTHING
  python run_all_studies.py

Or run each task individually:
  python src/train.py --config configs/config.yaml
  python src/studies.py profile
  python src/studies.py workers
  python src/studies.py batch
  python src/studies.py optimizers
  python src/studies.py accumulation

TASK 7 (INTERRUPT / RESUME)
1. In configs/config.yaml set training.interrupt_after_epoch: 3
2. Run python src/train.py
3. Set training.interrupt_after_epoch: null
4. Run python src/train.py --resume

The original Individual Project Proposal PDF is in proposal/ and is included unchanged.

Important:
- The supplied Lab 6 instructions say to start from the best model from Lab 3.
  No Lab 3 model/checkpoint was included in the materials provided, so this code
  uses the compact CNN from the Individual Project Proposal. Substitute the
  actual Lab 3 model if the instructor requires it.
- Experiment results, MLflow runs, plots, and trained checkpoints are created
  when you execute the scripts. They are not fabricated or pre-filled here.
- The Lab 6 instructions require a Git commit. This ZIP does not create or push
  a commit to the course repository.
