# :video_game: CSC 580 HW#4  Deep Q-Networks for Atari Pong

In HW#4 you implement the Deep Q-Network (DQN) of the Nature paper (Mnih et al., 2015) and train it to play the Atari game
Pong from the pixels on the screen. Training starts from a provided checkpoint at step 300,000, which still loses almost
every point, and continues to step 1,000,000: you will see your agent learn to return the ball and, in most runs, beat the computer.

Your job is to fill in the places marked `(*) TODO` in `dqn_core.py` (the replay buffer, the network, epsilon-greedy
exploration, and the TD target and loss), run the notebook, add your own experiment (Part 3) in the notebook, and answer
the questions in the answer sheet.

[**Assignment page**](https://condor.depaul.edu/ntomuro/courses/580/2027-winter/assign/HW4/hw4-2027winter.html)

<img src="pong.gif" alt="Pong" width="160">

## :file_folder: Files

- `dqn_core.py`: the core of DQN, seven short pieces of code labeled (A1)-(D2). **Your code goes here** (the places marked `(*) TODO`).
- `hw4_pong_dqn.ipynb`: the notebook that tests your code, runs the training, and produces every table and figure of the answer sheet. Its Part 3 cell is yours.
- `pong_utils.py`: the environment, the training loop `train()`, evaluation, the paddle-hit counter, plots and video. Read it, but do not change it.
- `pong_dqn_300k.pt`: the checkpoint at step 300,000 (27 MB): both networks and the optimizer state.
- `pong_dqn_300k_log.json`: the log of the first 300,000 steps that produced the checkpoint.
- `HW4-answer-sheet.docx`: the answer sheet.
- `requirements.txt`: the Python packages (gymnasium, ale-py, opencv-python, torch, numpy, matplotlib, imageio, imageio-ffmpeg, ipykernel).

Keep all the files in one folder. The training saves its checkpoints and logs in `runs/` in that folder.

## :gear: Setup

**You need a GPU**: on a CPU the training would take days.

- **Google Colab** (recommended): put all the files in one folder on your Google Drive, open the notebook from there,
  choose *Runtime -> Change runtime type -> T4 GPU*, and set `WORK_DIR` in the first code cell to your folder.
  Do not open the notebook from GitHub: it needs the other files next to it, and it saves your runs there.
  The notebook installs what Colab lacks.
- **Your own machine** with an NVIDIA GPU: `pip install -r requirements.txt` in a virtual environment (install torch for
  your GPU as shown on pytorch.org), then open the notebook in VS Code or Jupyter.

The main run takes about 50 minutes on a Colab T4, and Part 3 about the same again. If Colab disconnects, run the notebook
again: the training continues from the last checkpoint (one is saved every 50,000 steps). Start early: free Colab GPU time
is limited per day. See the **Setup** section of the assignment page for details.
