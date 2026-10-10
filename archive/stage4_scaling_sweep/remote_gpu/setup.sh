#!/bin/bash

# 1. Define your persistent absolute path
export MY_LIBS=/zooper2/mdmorsalin.mahmood/python_libs

# 2. Create the directory
mkdir -p $MY_LIBS

# 3. Force Python to read from this exact folder FIRST
export PYTHONPATH=$MY_LIBS:$PYTHONPATH

echo "Checking/Installing packages directly to $MY_LIBS..."

# 4. Use --target to forcefully drop files exactly here, bypassing system defaults
pip install --target=$MY_LIBS \
    pandas \
    numpy \
    wfdb \
    matplotlib \
    scikit-learn \
    "tensorflow[and-cuda]==2.21.0"

# 5. Set the Library Paths pointing to the new flat directory
export LD_LIBRARY_PATH=$MY_LIBS/nvidia/cudnn/lib:$MY_LIBS/nvidia/cuda_runtime/lib:$MY_LIBS/nvidia/cublas/lib:$MY_LIBS/nvidia/curand/lib:$MY_LIBS/nvidia/cufft/lib:$MY_LIBS/nvidia/cusolver/lib:$MY_LIBS/nvidia/cusparse/lib:$LD_LIBRARY_PATH

# 6. Hide unnecessary noise but keep GPU confirmation
export TF_CPP_MIN_LOG_LEVEL=0

echo "ALL PACKAGES READY!"
echo "Run your code with: python3 model4.py"
