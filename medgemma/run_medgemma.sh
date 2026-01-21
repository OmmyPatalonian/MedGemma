#!/bin/bash
set -e
### TO RUN:
### lab-tasks submit-script \ --name medgemma-finetune-infer \ --path /mnt/arcus/lab/project/src/medgemma/run_medgemma.sh \--gpu-count 4

### lab-tasks status --task scit507-kidney_long-running-task_9521
 
####  lab-tasks logs --task scit507-kidney_long-running-task_3322 --split 1 --errors

# USE ABSOLUTE PATHS FOR TASKS
PYTHONPATH=/mnt/arcus/lab/project/src/medgemma/LLaVA:$PYTHONPATH
PYSCRIPT="/mnt/arcus/lab/project/src/medgemma/medgemma2_0.py"
# Activate your medgemma39 conda environment and run the pipeline
conda run --no-capture-output -n medgemma39 python $PYSCRIPT
