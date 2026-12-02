#!/bin/bash
# 2026-11-25 batch: user asked for 15-20k iterations everywhere.
# 8192-env runs: 15000 iters; 4096-env site skills: 20000. Longest first.
set -euo pipefail
cd ~/microduck_rl/projects/microduck
Q=logs/queue; mkdir -p $Q/todo $Q/running $Q/done $Q/failed
add() { echo "$2 $3 $4 $5" > "$Q/todo/$1"; }
add 01_athlete     Mjlab-Athlete-Flat-MicroDuck             8192 15000 13
add 02_crazy       Mjlab-Crazy-Flat-MicroDuck               8192 15000 11
add 03_breakdance  Mjlab-Breakdance-Flat-MicroDuck          8192 15000 11
add 04_getbackup   Mjlab-StandUp-Flat-MicroDuck             4096 20000 7
add 05_rollers     Mjlab-Velocity-Flat-MicroDuck-Rollers    4096 20000 7
add 06_sitstand    Mjlab-SitStand-Flat-MicroDuck            4096 20000 6
add 07_grab        Mjlab-GroundPick-Flat-MicroDuck          4096 20000 6
add 08_kick        Mjlab-BallKick-Flat-MicroDuck            4096 20000 6
ls $Q/todo
