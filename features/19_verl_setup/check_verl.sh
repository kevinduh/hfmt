#!/bin/bash
# Smoke test of verl on our grid (feature 19, group A): 5 GRPO steps of Qwen3-0.6B, as a full fine-tune and with LoRA, on
# one GPU shared by verl's trainer and vLLM through MPS. Made-up sentences; W&B runs offline, so nothing is uploaded.
# Submit from the repo root:
#
#   sbatch features/19_verl_setup/check_verl.sh [output folder]      # default: outputs/p19_smoke-<job id>
#
# Only the full fine-tune, once per learning rate (no LoRA, no exports):
#
#   FULL_LRS="1e-5 1e-6" sbatch features/19_verl_setup/check_verl.sh
#
# Read the lines starting with PASSED or FAILED; the last one is the overall result.
#SBATCH --partition=gpu --gres=gpu:a100:1 --cpus-per-task=8 --mem=64G --time=01:30:00
#SBATCH --job-name=p19_smoke --output=%x-%j.out
set -o pipefail
export HFMT_ROOT=$PWD
here=$HFMT_ROOT/features/19_verl_setup
out=$(realpath -m "${1:-outputs/p19_smoke-$SLURM_JOB_ID}")
if [ -z "$SLURM_JOB_ID" ] || [ -z "$TMPDIR" ]; then echo "check_verl.sh: run it with sbatch (needs a job's TMPDIR)" >&2; exit 1; fi
if [ ! -f "$here/check_verl.py" ]; then echo "check_verl.sh: submit from the repo root" >&2; exit 1; fi
model=Qwen/Qwen3-0.6B
export HF_HUB_OFFLINE=1 HFMT_ENV=hfmt-verl-0.10
mkdir -p "$out"
source install/path.sh || exit 1
export PYTHONPATH=$HFMT_ROOT:$here        # verl imports PrintingCallback from check_verl
check=$here/check_verl.py
failed=0
result() {   # result <0 = passed> <what>
    if [ "$1" = 0 ]; then echo "PASSED $2"; else echo "FAILED $2"; failed=1; fi
}
nvidia-smi --query-gpu=name,driver_version,compute_mode,memory.total --format=csv
echo "job variables: CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES=$ROCR_VISIBLE_DEVICES TMPDIR=$TMPDIR"

# 1. GPU setup. Slurm sets the AMD variable too, and verl refuses to run with both.
unset ROCR_VISIBLE_DEVICES
for try in 1 2 3 4 5 6; do     # exclusive-process GPUs, as in egs/job.sh
    err=$(python -c "import torch; torch.zeros(1, device='cuda')" 2>&1) && break
    if [ "$try" = 6 ]; then echo "$err"; echo "FAILED the GPU is not usable"; exit 1; fi
    echo "GPU not usable (try $try)"; sleep 30
done

echo "== control: two processes on the GPU without MPS (must fail if compute_mode above is Exclusive_Process)"
mode=$(nvidia-smi --query-gpu=compute_mode --format=csv,noheader | head -1)
python "$check" two_processes > "$out/two_processes_without_mps.log" 2>&1; code=$?
grep "^two_processes" "$out/two_processes_without_mps.log"
if [ "$mode" = Exclusive_Process ]; then
    [ "$code" != 0 ] && grep -q "busy or unavailable" "$out/two_processes_without_mps.log"
    result $? "without MPS, a second process is refused"
else
    echo "NOTE compute mode is $mode, so this node doesn't show whether MPS is needed"
fi

echo "== MPS"
export CUDA_MPS_PIPE_DIRECTORY=$TMPDIR/mps_pipe CUDA_MPS_LOG_DIRECTORY=$TMPDIR/mps_log
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
stop_mps() { echo quit | timeout 60 nvidia-cuda-mps-control > /dev/null 2>&1; cp "$CUDA_MPS_LOG_DIRECTORY"/*.log "$out/" 2>/dev/null; }
nvidia-cuda-mps-control -d; code=$?
if [ "$code" != 0 ]; then echo "FAILED MPS doesn't start"; exit 1; fi
trap stop_mps EXIT
export CUDA_VISIBLE_DEVICES=0      # the daemon numbers the job's GPUs from 0 for its clients
python "$check" two_processes
code=$?; result $code "with MPS, two processes share the GPU"
if [ "$code" != 0 ]; then exit 1; fi

# 2. Two short GRPO runs.
export RAY_ADDRESS=local RAY_TMPDIR=$TMPDIR      # an own Ray for this job, not one found in /tmp/ray
python "$check" data "$TMPDIR/data" || exit 1

train() {   # train <name> <learning rate> [more verl settings]: 5 steps; checkpoints in $TMPDIR, logs and metrics in $out
    local name=$1 lr=$2; shift 2
    mkdir -p "$out/wandb_$name"
    echo "== train $name, learning rate $lr (log: $out/$name.log)"
    # use_fused_kernels (verl's default: true) compiles a kernel at run time; this env's nvcc (13.5) and CUDA headers (13.0)
    # don't match, so that fails (job 1501736).
    # Ray's CPU count is a number for its bookkeeping: verl reserves up to 10 CPUs at once and would wait forever for them.
    WANDB_MODE=offline WANDB_DIR=$out/wandb_$name VERL_FILE_LOGGER_PATH=$out/$name.jsonl PYTHONUNBUFFERED=1 \
    timeout -k 60 30m python -m verl.trainer.main_ppo \
        hydra.run.dir="$TMPDIR/hydra_$name" \
        ray_kwargs.ray_init.num_cpus=32 \
        algorithm.adv_estimator=grpo \
        data.train_files="$TMPDIR/data/train.parquet" data.val_files="$TMPDIR/data/dev.parquet" \
        data.train_batch_size=16 data.max_prompt_length=128 data.max_response_length=64 \
        data.dataloader_num_workers=1 +data.apply_chat_template_kwargs.enable_thinking=False \
        actor_rollout_ref.model.path=$model \
        +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
        actor_rollout_ref.model.use_fused_kernels=false \
        actor_rollout_ref.actor.optim.lr=$lr actor_rollout_ref.actor.ppo_mini_batch_size=8 \
        'actor_rollout_ref.actor.checkpoint.save_contents=[model,optimizer,extra,hf_model]' \
        actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.n=4 \
        actor_rollout_ref.rollout.tensor_model_parallel_size=1 actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
        actor_rollout_ref.rollout.agent.num_workers=2 \
        reward.num_workers=2 reward.custom_reward_function.path="$check" \
        'trainer.logger=[console,file,wandb]' trainer.log_val_generations=0 \
        trainer.project_name=p19_smoke trainer.experiment_name="$name" \
        trainer.n_gpus_per_node=1 trainer.nnodes=1 trainer.total_epochs=10 trainer.total_training_steps=5 \
        trainer.save_freq=5 trainer.test_freq=5 trainer.resume_mode=disable \
        trainer.default_local_dir="$TMPDIR/ckpt_$name" \
        trainer.checkpoint_callback_class=check_verl.PrintingCallback \
        "$@" > "$out/$name.log" 2>&1
    local code=$?
    if [ "$code" != 0 ]; then
        echo "exit code $code (124: stopped after 30 minutes); errors in the log:"
        grep -nE "Error|error:|busy or unavailable|out of memory" "$out/$name.log" | cut -c1-250 | tail -8
    fi
    result $code "$name: training ends normally"
    python "$check" report "$out/$name.jsonl"; result $? "$name: 5 steps trained, no collapse"
    grep -q "wobblefrotz" "$out/$name.log"; result $? "$name: the marker was printed"
}

finish() {
    if [ "$failed" = 0 ]; then echo "PASSED all checks ($out)"; exit 0; fi
    echo "FAILED at least one check ($out)"; exit 1
}

if [ -n "$FULL_LRS" ]; then
    for lr in $FULL_LRS; do train "full_lr$lr" "$lr"; rm -rf "$TMPDIR/ckpt_full_lr$lr"; done
    finish
fi

train full 1e-6       # 1e-4 makes the model collapse in the first step (job 1501830)
python "$check" search "$out/wandb_full"; code=$?
[ "$code" = 1 ]; result $? "full: no text in the W&B files (WANDB_CONSOLE=$WANDB_CONSOLE)"

# The LoRA run is also the control of the W&B check: console capture on, so the marker must be found.
# enforce_eager skips vLLM's graph compilation (minutes); the full run above covers it.
unset WANDB_CONSOLE
train lora 1e-4 actor_rollout_ref.model.lora_rank=8 actor_rollout_ref.model.lora_alpha=16 \
    'actor_rollout_ref.model.target_modules=[q_proj,v_proj]' actor_rollout_ref.model.lora.merge=true \
    actor_rollout_ref.rollout.enforce_eager=true
python "$check" search "$out/wandb_lora"
result $? "lora: control, with console capture on the text is found"
export WANDB_CONSOLE=off

# 3. The exported models, in the core environment, on the CPU.
echo "highest memory use of the job so far:"; sstat -j "$SLURM_JOB_ID.batch" --format=MaxRSS,AveCPU 2>/dev/null
du -sh "$TMPDIR"/ckpt_*/global_step_5 2>/dev/null
check_export() (   # check_export <name>, in a subshell with its own environment
    export HFMT_ENV=hfmt-core-tfmr-5.18 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4
    source install/path.sh && python "$check" export $model "$TMPDIR/ckpt_$1/global_step_5/actor/huggingface" "$1"
)
check_export full > "$out/export_full.log" 2>&1 & full_pid=$!
check_export lora > "$out/export_lora.log" 2>&1 & lora_pid=$!
wait $full_pid; full_code=$?
wait $lora_pid; lora_code=$?
grep -h "^export" "$out/export_full.log" "$out/export_lora.log"
result $full_code "full: the exported model loads in hfmt-core-tfmr-5.18 and the right weights changed"
result $lora_code "lora: the exported model loads in hfmt-core-tfmr-5.18 and the right weights changed"

finish
