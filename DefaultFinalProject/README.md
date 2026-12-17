# :checkered_flag: CSC 580 Default Final Project

The default final project has two options. Choose **one** of them (only one!). Both are graded equally.

[**Default Final Project page**](https://condor.depaul.edu/ntomuro/courses/580/2027-winter/assign/FinalProject/default-final-project-2027winter.html) (deliverables and due date)

## :red_car: Option 1: Driving Policies in Highway-Env

Train driving agents with DQN and PPO (Stable-Baselines3) in `highway-fast-v0`, compare them with a rule-based driver
that you write, study the discount factor and the design of the reward (speed vs. safety, and a reward the agent exploits),
and test your agents in traffic they were not trained on. Runs on a CPU: no GPU is needed.

[**Option 1 page**](https://condor.depaul.edu/ntomuro/courses/580/2027-winter/assign/FinalProject/default-1-Highway.html)

[![Highway-Env](highway-env.gif)](highway-env.gif)

## :brain: Option 2: Post-training an LLM with RL (RLVR)

Post-train a small language model (Qwen2.5-0.5B-Instruct, with LoRA) with GRPO (Hugging Face TRL) and verifiable rewards
on multi-step arithmetic. You write the reward functions, run a baseline and your own experiments, and watch the model
hack a flawed reward. Runs on Google Colab with the free T4 GPU.

[**Option 2 page**](https://condor.depaul.edu/ntomuro/courses/580/2027-winter/assign/FinalProject/default-2-RLVR.html)

## :file_folder: Files

- `highway_starter.ipynb`: the starter notebook for Option 1.
- `rlvr_starter.ipynb`: the starter notebook for Option 2.
- `highway-env.gif`: the picture above.

Each notebook is self-contained: its first cells install the packages it needs, and it saves the results of every run
to a `runs` folder (on your Google Drive when you use Colab). Your repository must include that folder.

## :gear: Setup

**Google Colab** (both options): download the notebook, then in Colab click File -> Upload notebook (or open it from
this repository: File -> Open notebook -> GitHub tab). Option 1 runs on the free CPU runtime; Option 2 needs the T4 GPU
runtime (Runtime -> Change runtime type).

**Your own computer** (Option 1 only): in a virtual environment,
```
pip install "highway-env==1.12.2" "stable-baselines3==2.9.2" "imageio[ffmpeg]"
```
then open the notebook in VS Code or Jupyter. You can run several experiments at once in separate processes.

Read the **Compute** section of your option's page before you start: the runs take hours, so start early.
