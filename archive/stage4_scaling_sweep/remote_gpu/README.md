# Remote GPU training

The scaling study was too slow to train locally on CPU, so the stage 4 runs were
executed on a university SLURM cluster inside a Podman container with an
NVIDIA RTX 6000.

| File | What it does |
|---|---|
| `Dockerfile` | Container image — `tensorflow:latest-gpu` plus pandas, scikit-learn, matplotlib and wfdb |
| `setup.sh` | Installs the dependencies to persistent cluster storage and wires up the CUDA library paths |
| `run_job.sh` | SLURM batch script: 1 GPU, 10 CPUs, 32 GB, 3 h limit; runs training then verification inside the container |

Submit with:

```bash
sbatch run_job.sh
```

The job runs `model4.py` and `verify_model3.py` from
[the parent folder](../) inside the container, against the dataset mounted
alongside the code.

`setup.sh` installs with `pip --target` rather than `pip --user`, so everything
lands flat in one directory. That keeps the Python version out of `PYTHONPATH`
and `LD_LIBRARY_PATH`, which matters because TensorFlow has to find the bundled
cuDNN and cuBLAS libraries at those paths to use the GPU at all.

Cluster paths (`/zooper2/...`) are left as they were, so the scripts read as
they actually ran.
