# Settings of hfmt-verl-0.10-full, sourced when the environment is activated.
# No cluster modules: the wheels bring their own CUDA 13 libraries, and path.sh has unloaded the core environments' 12.8.

# Nothing leaves the machine by itself: vLLM and Ray send usage reports unless told not to, and W&B uploads the printed
# text, which can hold data (CLAUDE.md, "Data confidentiality"); verl calls wandb.init without turning that off.
export VLLM_NO_USAGE_STATS=1 RAY_USAGE_STATS_ENABLED=0
export WANDB_CONSOLE=off WANDB_ERROR_REPORTING=false
