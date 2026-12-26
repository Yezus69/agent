#!/bin/bash
# One game learned from its pictures: the learner, the reviewer and the coach side by side. A run that exists goes on from where it was.
# reflex/run.sh NAME GAME "CARDS" FIRST LAST HOURS [options of the learner]      processors FIRST to LAST-1
# runs/lab/reflex/NAME/coach.sh starts its coach (goal, options). To stop everything: touch STOP and STOP_COACH in that folder.
# COACHED=OTHER reflex/run.sh ...: no coach of its own; the ways and the eye are those of the run OTHER, and its pictures go to that coach.
cd "$(dirname "$0")/.." || exit 1; export FIRST=$4; name=$1; game=$2; cards=$3; first=$4; last=$5; hours=$6; shift 6; home=runs/lab/reflex/$name; python=~/venvs/gpu/bin/python
mkdir -p $home; touch $home/STOP $home/STOP_COACH
while pgrep -f "python -m reflex\.(learn|review|coach) $name( |$)" > /dev/null; do sleep 0.5; done
rm -f $home/STOP $home/STOP_COACH; echo "$game" > $home/game
[ -n "$COACHED" ] && mkdir -p runs/lab/reflex/$COACHED/spool && for f in ladder.json names.json wishes.json sense.pt spool; do ln -sfn ../$COACHED/$f $home/$f; done
[ -f $home/learn.jsonl ] && cat $home/learn.jsonl >> $home/learn_all.jsonl && rm $home/learn.jsonl
port=$((20000 + $(echo $name | cksum | cut -d" " -f1) % 9000))
nohup capped --max ${MAX:-30G} $python -m reflex.learn $name --game $game --cards $cards --first $first --cores $last --hours $hours --port $port "$@" > $home/learn.log 2>&1 &
(sleep 60; exec nohup nice -n 12 $python -m reflex.review $name --game $game > $home/review.log 2>&1) &
[ -f $home/coach.sh ] || exit 0
(until nice -n 12 bash $home/coach.sh || [ -e $home/STOP_COACH ]; do echo "$(date +%H:%M:%S) the coach fell over and starts again" >> $home/coach.log; sleep 5; done) > $home/coach.out 2>&1 &
