#!/bin/bash
A=/c/Users/Asav/source/repos/agent
cd $A
until [ -s runs/s3/b5/pid ]; do sleep 20; done
bash runs/s3/fm4/extract.sh runs/s3/b5 2 2 runs/s3/b5/pid
