# :deciduous_tree: CSC 580 HW#3  Snake Game by Q-Learning

In HW#3 you teach a snake to play the Snake game by Q-Learning. Part 1: complete a Q-Learning agent (including the data
structure of its Q-table), then train and evaluate it. Part 2: experiments on reward shaping (how the rewards we design
change what the agent learns) and on exploration (epsilon).

Your job is to complete the functions marked `# (A)` in `Agent.py`, run the commands on the assignment page,
and answer the questions in the answer sheet.

[**Assignment page**](https://condor.depaul.edu/ntomuro/courses/580/2027-winter/assign/HW3/hw3-2027winter.html)

[![Snake game](snake-small.gif)](snake.gif)

## :file_folder: Files

- `SnakeEnv.py`: the environment (class `SnakeEnv`). Completely done: read the docstring at the top.
- `Agent.py`: the Q-Learning agent (class `Agent`). **Your code goes here** (the functions marked `# (A)`).
- `QLearning.py`: plays the game with your agent: training, evaluation, random baseline (Part 1). Completely done.
- `Experiments.py`: runs the Part 2 experiments; prints a table, saves a csv file and a chart. Completely done.
- `requirements.txt`: the Python packages (gymnasium, matplotlib, numpy).
- `HW3-answer-sheet.docx`: the answer sheet.

Keep all the .py files in one folder.

## :gear: Setup

The game opens a Turtle graphics window, so this assignment runs as Python scripts from the command line **on your own
computer**. It does not run on Google Colab or in a Jupyter notebook. No GPU is needed.

In a terminal, in the folder with the files:
```
python -m venv venv             # macOS/Linux: python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python QLearning.py random      # check the setup: a snake making random moves
```
Turtle needs Tk (the `tkinter` module), which is not a pip package: check it with `python -m tkinter` (a small window
should open). See the **Setup** section of the assignment page for details and what to do if it does not work.
