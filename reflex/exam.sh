#!/bin/bash
# The exam of a run as it is now: the frozen network in the untouched game, in real time. No language model.
# reflex/exam.sh NAME GAME CARD FIRST LAST SEED MINUTES KIND:LIVES...      processors FIRST to LAST-1, shared by the kinds, which all sit at the same time.
#   told: the list of places and the eye that names them say where to go next     alone: nothing but the weights, it tells itself     mute: nobody tells it anything
#   black, blind: like told, alone, but with a black picture
# Everything it used and what came out: runs/lab/reflex/NAME/exam_SEED. A folder that is there already is examined as it is.
cd "$(dirname "$0")/.."; name=$1; game=$2; card=$3; first=$4; last=$5; seed=$6; minutes=$7; shift 7
home=runs/lab/reflex/$name; to=$home/exam_$seed; python=~/venvs/gpu/bin/python
mkdir -p $to; [ -f $to/last.pt ] || { cp $home/{last.pt,ladder.json,names.json,sense.pt} $to/; cp -r $home/saves $to/ 2>/dev/null; }
declare -A flags=([told]="" [alone]="--alone" [mute]="--mute" [black]="--black" [blind]="--alone --black")
all=0; for x in "$@"; do all=$((all + ${x#*:})); done
k=0; for x in "$@"; do
  kind=${x%:*}; lives=${x#*:}; end=$((first + (last - first) * lives / all)); k=$((k + 1)); film=""; [ $kind = told ] || [ $kind = alone ] && film="--film $to/$kind"
  taskset -c $first-$((end - 1)),$((first + 64))-$((end + 63)) $python -m reflex.exam $name/exam_$seed --game $game --card $card --minutes $minutes --slow --steady 0.7 \
    --lives $lives --seed $((seed * 10 + k)) $film ${flags[$kind]} > $to/exam_$kind.txt 2>&1 &
  all=$((all - lives)); first=$end; sleep 12
done
wait; $python -m reflex.look exam $name/exam_$seed
