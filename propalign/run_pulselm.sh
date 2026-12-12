#!/bin/bash
# Full PulseLM run queue (sequential, 4 CPU threads). ~1 step/s on 4 cores.
set -e
cd "$(dirname "$0")"
D=/home/user/data/pulselm_subset; O=runs_pulselm; A=$O/ablations
mkdir -p $O $A
WEAR=dalia,wesad,wildppg,earset
M="--data $D --epochs 5 --steps_per_epoch 400"
B="--data $D --epochs 4 --steps_per_epoch 250 --out $A"
python3 train.py --mode propalign  $M --out $O                      > $O/propalign.log 2>&1
python3 train.py --mode supervised $M --out $O                      > $O/supervised.log 2>&1
python3 train.py --mode clip       $M --out $O                      > $O/clip.log 2>&1
python3 train.py --mode propalign  $M --out $O --exclude_ds $WEAR --tag _nowear > $O/propalign_nowear.log 2>&1
python3 train.py --mode supervised $M --out $O --exclude_ds $WEAR --tag _nowear > $O/supervised_nowear.log 2>&1
python3 train.py --mode propalign $B --tag _base                    > $A/propalign_base.log 2>&1
python3 train.py --mode propalign $B --tag _nocrps --crps_w 0       > $A/propalign_nocrps.log 2>&1
python3 train.py --mode regress   $B --tag _base                    > $A/regress_base.log 2>&1
python3 train.py --mode propalign $B --tag _coarse90 --coarsen 0.9  > $A/propalign_coarse90.log 2>&1
python3 train.py --mode regress   $B --tag _coarse90 --coarsen 0.9  > $A/regress_coarse90.log 2>&1
python3 train.py --mode propalign $B --tag _coarse50 --coarsen 0.5  > $A/propalign_coarse50.log 2>&1
python3 train.py --mode propalign $B --tag _n10k --n_train 10000    > $A/propalign_n10k.log 2>&1
python3 train.py --mode propalign $B --tag _n40k --n_train 40000    > $A/propalign_n40k.log 2>&1
echo ALL_DONE
