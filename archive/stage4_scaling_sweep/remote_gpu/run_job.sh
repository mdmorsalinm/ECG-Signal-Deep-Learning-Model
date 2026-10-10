#!/bin/bash
#SBATCH --job-name=ecg_training
#SBATCH --output=/zooper2/mdmorsalin.mahmood/ecg-signal/terminal_output.txt
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=32gb
#SBATCH --time=03:00:00

# Navigate to code directory
cd /zooper2/mdmorsalin.mahmood/ecg-signal

# Run Podman (All on one line to prevent invisible character crashes!)
podman --root /zooper2/mdmorsalin.mahmood/podman_storage --cgroup-manager=cgroupfs run --rm --device nvidia.com/gpu=all --ipc=host -v /zooper2/mdmorsalin.mahmood:/workspace:Z --workdir /workspace/ecg-signal localhost/ecg_env bash -c "python3 model4.py && python3 verify_model3.py"
