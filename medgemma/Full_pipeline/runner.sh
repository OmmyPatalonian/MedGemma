#!/bin/bash

### TO RUN: lab-tasks submit-script --name long-running-task --path /mnt/arcus/lab/project/src/OM_CT/run_totalseg.sh --gpu-count 4

####https://forum.arcus.chop.edu/t/arcus-tasks-documentation/463

### lab-tasks status --task scit507-kidney_long-running-task_9521

####  lab-tasks logs --task scit507-kidney_long-running-task_3322 --split 1 --errors



#  USE ABSOLUTE PATHS FOR TASKS 
PYSCRIPT="/mnt/arcus/lab/project/src/medgemma/Full_pipeline/runall_withwindow.py"


###KSNLP is the name on my conda env change 
conda run --no-capture-output -n KSNLP python $PYSCRIPT