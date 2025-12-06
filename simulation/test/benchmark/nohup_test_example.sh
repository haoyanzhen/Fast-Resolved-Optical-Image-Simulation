#!/bin/bash

# conda activate torch
nohup conda run -n torch python timecost_stampsize.py > test.log 2>&1 &
