#!/bin/bash

### TO RUN: lab-tasks submit-script --name long-running-task --path /home/loganj2/arcus/project/src/JOEY_CT/runcontrast.sh --gpu-count 4
#  USE ABSOLUTE PATHS FOR TASKS 
#PYSCRIPT="/mnt/arcus/lab/project/src/medgemma/MedGemma.py"


#PYSCRIPT="/mnt/arcus/lab/project/src/medgemma/Local_MedGemma.py"


#PYSCRIPT="/mnt/arcus/lab/project/src/medgemma/humedgemma.py"


#PYSCRIPT="/mnt/arcus/lab/project/src/medgemma/h2medgemma.py"


PYSCRIPT="/mnt/arcus/lab/project/src/medgemma/reprompthumedgemma.py"



###KSNLP is the name on my conda env
conda run --no-capture-output -n KSNLP python $PYSCRIPT