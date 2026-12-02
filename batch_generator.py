#!/usr/bin/env python3

SCRIPT_TEMPLATE = """#!/bin/bash

#SBATCH --job-name={name}
#SBATCH --partition={partition}
#SBATCH --time=00:30:00
#SBATCH --nodes={nodes}
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task={node_gpus}
#SBATCH --cpus-per-task={node_gpus}

WORKING_DIRECTORY=$SLURM_SUBMIT_DIR
VENV_NAME=$WORKING_DIRECTORY/venv
DATA_DIR=$WORKING_DIRECTORY/data
CHECKPOINTS_DIR=/scratch/$USER/{name}/checkpoints
LOG_DIR=$WORKING_DIRECTORY/logs

# Optional: print useful job info
echo "Running on host: $(hostname)"
echo "Job started at: $(date)"
echo "SLURM job ID: $SLURM_JOB_ID"

# Load required modules
module purge
module load python
module load cuda
module load openmpi

# Activate Python virtual environment
source $VENV_NAME/bin/activate

# Set any environment variables or configuration options
export PYTHONUNBUFFERED=1
export HF_HOME=/scratch/$USER/hf_cache

head_node_ip=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
echo "Head node IP: $head_node_ip"

# Move to job directory
cd $SLURM_SUBMIT_DIR

# Run the Python script
{command}

# deactivate virtual environment
deactivate
"""

NAME_TEMPLATE = "{mode}-{partition}{full}-{optimizer}-{model}"

COMMAND_TEMPLATE = "accelerate launch {backend}--num_processes {num_processes} --num_machines {nodes} --main_process_ip $head_node_ip --main_process_port 29500 llm_fine_tuning.py --num-epochs={epochs} --subset={subset} --model={model}{full_model} --optim={optimizer} --output-dir=$CHECKPOINTS_DIR"

SRUN_COMMAND_TEMPLATE = "srun python {srun_script} --num-epochs={epochs} --subset={subset} --model={model}{full_model} --optim={optimizer} --output-dir=$CHECKPOINTS_DIR"

DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-135M"
DEFAULT_DATASET = "yelp/yelp_review_full"


def make_batch_script(
    mode="sequential",
    nodes=1,
    partition='l4',
    model=DEFAULT_MODEL,
    optimizer='adafactor',
    full_model=0,
    epochs=1,
    subset=1.0,
):
    small_model = model.split('/')[-1]
    name = NAME_TEMPLATE.format(
        mode=mode,
        partition=partition,
        full='-full' if full_model else '',
        optimizer=optimizer,
        model=small_model,
    )
    if mode == 'sequential':
        if nodes != 1:
            raise ValueError("Sequential mode always uses 1 node.")
        nodes = 1
        node_gpus = 1
        num_processes = nodes * node_gpus
        command = COMMAND_TEMPLATE.format(
            backend="",
            num_processes=num_processes,
            nodes=nodes,
            epochs=epochs,
            subset=subset,
            model=model,
            full_model=" --full-model=1" if full_model else "",
            optimizer=optimizer
        )
    elif nodes == 1:
        node_gpus = 2
        num_processes = nodes * node_gpus

        if mode == 'data-parallel':
            backend="--multi-gpu "
        elif mode == 'fsdp':
            backend = "--use_fsdp --fsdp_auto_wrap_policy=SIZE_BASED_WRAP --fsdp_sharding_strategy=FULL_SHARD "
        elif mode == 'deepspeed':
            backend = "--use_deepspeed --zero_stage=3 "

        command = COMMAND_TEMPLATE.format(
            backend=backend,
            num_processes=num_processes,
            nodes=nodes,
            epochs=epochs,
            subset=subset,
            model=model,
            full_model=" --full-model=1" if full_model else "",
            optimizer=optimizer
        )
    elif nodes > 1:
        node_gpus = 2
        num_processes = nodes * node_gpus
        if mode == 'data-parallel':
            srun_script = "run_multinode.py multi-gpu"
        elif mode == 'fsdp':
            srun_script = "run_multinode.py fsdp"
        elif mode == 'deepspeed':
            srun_script = "run_multinode.py deepspeed"
        else:
            raise NotImplementedError(f"Unknown mode: '{mode}'")
        command = SRUN_COMMAND_TEMPLATE.format(
            srun_script=srun_script,
            epochs=epochs,
            subset=subset,
            model=model,
            full_model=" --full-model=1" if full_model else "",
            optimizer=optimizer
        )
    else:
        raise NotImplementedError(f"Unknown mode: '{mode}'")

    return SCRIPT_TEMPLATE.format(
        name=name,
        partition=partition,
        nodes=nodes,
        node_gpus=node_gpus,
        command=command,
    )


interesting_settings = {
    DEFAULT_MODEL: [
        {
            'partition': partition,
        }
        for partition in ['l4', 'i7_h200']
        for full in [False, True]
        for optimizer in ['adafactor', 'adam']
        for mode in ['sequential', 'data-parallel']
    ]
}


print(make_batch_script(mode='data-parallel', partition='i7_h200', model="Qwen/Qwen3-4B", full_model=True))
