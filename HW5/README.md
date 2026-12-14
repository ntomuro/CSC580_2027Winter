# :snail: CSC 580 HW#5  Policy Gradients: from REINFORCE to PPO

In HW#5 the agent learns the policy itself, by gradient ascent on the expected return. You build three methods one step at a time,
each fixing a problem of the one before: REINFORCE (with reward-to-go and a baseline), actor-critic with GAE, and PPO.
Everything runs on CartPole-v1 on a CPU (no GPU needed). At the end you compare your PPO with the Stable-Baselines3 implementation.

Your job is to fill in the places marked `(*) TODO` in `pg_core.py`, run the notebook, add your own experiment (Part 4)
at the end of the notebook, and answer the questions in the answer sheet.

[**Assignment page**](https://condor.depaul.edu/ntomuro/courses/580/2027-winter/assign/HW5/hw5-2027winter.html)

## :file_folder: Files

- `pg_core.py`: the core computations of the three methods, six short functions. **Your code goes here** (the places marked `(*) TODO`).
- `hw5_policy_gradients.ipynb`: the notebook that tests your code and runs all the experiments of Parts 1-3, with an empty cell for Part 4.
- `pg_utils.py`: the networks, rollouts, training loops, evaluation and plots. Read it, but do not change it.
- `HW5-answer-sheet.docx`: the answer sheet.
- `requirements.txt`: the Python packages (gymnasium, torch, numpy, matplotlib, stable-baselines3, ipykernel).

Keep `pg_core.py` and `pg_utils.py` in the same folder as the notebook.
The notebook saves the raw results of all runs to `hw5_results.npz`: submit it with the notebook.

## :gear: Setup

On your own computer: `pip install -r requirements.txt` (in a virtual environment), then open the notebook in VS Code or Jupyter.
On Google Colab: the notebook needs `pg_core.py`, `pg_utils.py` and `requirements.txt` too, and you must download `hw5_results.npz`
before the session ends. Parts 1-3 take about 5-15 minutes on a CPU (Colab's free CPU runtime is enough).
See the **Setup** section of the assignment page for step-by-step instructions for both.
