#!/bin/bash
set -e

mamba install --yes -c conda-forge graphviz python-graphviz
mamba run pip install --no-cache-dir -r /tmp/requirements.txt
mamba run pip install --no-cache-dir -e /home/jovyan/work/lib
