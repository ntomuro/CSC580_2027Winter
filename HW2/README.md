# :robot: CSC 580 HW#2  Cliff Walking: Dynamic Programming, Monte Carlo and TD

In HW#2 you solve the Cliff Walking gridworld (Example 6.6 in Sutton & Barto) in three different ways and compare the answers:
Value Iteration (Dynamic Programming), Monte Carlo control, and SARSA and Q-Learning (Temporal-Difference learning).

Your job is to fill in the places marked `(*) TODO` in `cliff_agents.py`, run the notebook, add your own experiment (Part 4)
at the end of the notebook, and answer the questions in the answer sheet.

[**Assignment page**](https://condor.depaul.edu/ntomuro/courses/580/2027-winter/assign/HW2/hw2-2027winter.html)

## :file_folder: Files

- `cliff_agents.py`: Value Iteration and the three learning agents. **Your code goes here** (the places marked `(*) TODO`).
- `hw2_cliffwalking.ipynb`: the notebook that tests your code and runs all the experiments of Parts 1-3, with an empty cell for Part 4.
- `cliff_utils.py`: the environment, the training and evaluation loops, and the plots. Read it, but do not change it.
- `HW2-answer-sheet.docx`: the answer sheet.
- `requirements.txt`: the Python packages (gymnasium 1.2 or later, numpy, matplotlib, ipykernel).
- `cliffwalking.png`: the picture of the grid.

Keep `cliff_agents.py` and `cliff_utils.py` in the same folder as the notebook.

## :gear: Setup

On your own computer: `pip install -r requirements.txt` (in a virtual environment), then open the notebook in VS Code or Jupyter.
On Google Colab: the notebook needs `cliff_agents.py`, `cliff_utils.py` and `requirements.txt` too.
See the **Setup** section of the assignment page for step-by-step instructions for both.
