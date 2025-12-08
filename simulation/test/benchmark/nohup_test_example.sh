#!/bin/bash

source ~/anaconda3/etc/profile.d/conda.sh
conda activate torch
# nohup conda run -n torch python timecost_stampsize.py > test.log 2>&1 &
nohup python timecost_stampsize.py > test.log 2>&1 &
conda deactivate
