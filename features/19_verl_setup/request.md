## General goals
Create scripts for verl so that we can run reinforcement learning experiments.
Specifically, create a file hfmt/rl_translation.py that works similarly to hfmt/sft_translation.py
That script takes in config file (which specifies data, RL hyperparameters, and general training/system hyperparameters)
and then runs RL training on a provided checkpoint or base model (LoRA or full fine-tune). 

I imagine we'll also need to create the associated hydra configuration code in conf/ and other places.
We also need something like egs/launch.sh for submitting jobs to the grid. 

One important design decision is we want this code path to not intefere with the core code (sft_translation.py, cpt_monotext_bitext.py, inf_translation.py etc.). In other words, people running those core functionalities should not be required to change how they run things now, and the RL VERL feature here is considered as an optional add-on to the repo. 
If it is cleaner to create separate launch scripts and hydra config to make this possible, then it's fine -- let's discuss. 

I am imagine the following use scenarios: 
- The standard usage for this repo is just SFT and CFT
- The checkpoints can then be saved, and optionally one can then start separate RL VERL training 
- Those RL trained checkpoints can then be merged back and we can run inference and other standard functionalities. 

## Specific requirements 

1. Parquet data files: 
  VERL requires this as input so we also need a preprocessing script that turns raw bitext files into parquet. Does this mean the data options for hydra should be different? Maybe. Let's discuss the ramifications. Additionally, we may want to consider a filtering feature included in this parquet conversion script: specifically, we may want to choose sentences that is not too hard nor too easy for the provided checkpoint, so that RL can do its work. 

2. Environments
  We can use hfmt-verl-0.10 for example. But how is the environment specified? Consider the usage scenario above and design of the launch scripts. 

3. RL options
  What RL features in VERL should we expose? At the very least, we're interested in PPO, GRPO, DAPO, DrGRPO. Also, we need to allow a way to implement reward function. We're focusing on machine translation tasks, so I imagine reward will be things like BLEU or quality estimation. Ideally we'll implement a few standard reward functions. 

4. GPU setup:
  There are some issues specific to our grid that we may want to resolve in the launch scripts. First: unset ROCR_VISIBLE_DEVICES - since there's no AMD. Second, do something like below for Exclusive_Process issues:
```export CUDA_MPS_PIPE_DIRECTORY=$TMPDIR/mps_pipe
export CUDA_MPS_LOG_DIRECTORY=$TMPDIR/mps_log
mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
nvidia-cuda-mps-control -d```