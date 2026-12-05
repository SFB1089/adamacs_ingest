# SR and DR fits on the "ours_slope" tree (column 2 = fitted slope), seeds 0 and 42, GPUs 1-3 (never GPU 0).
# usage (BUGPU): launch_slope.sh MOUSE [MOUSE ...]
B=~/drift_bench_behav; P=~/miniconda3/envs/v1audit-models/bin/python
cd $B/dm; export PYTHONPATH=$B/dm/src
BC="0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23"
i=${GPU_START:-0}; mkdir -p $B/logs
for m in "$@"; do
  SC=$(ls /mnt/data/leonk/inception_loops_input/split_data/$m | grep _global | sed s/_global//)
  for arm in SR DR; do for SEED in 0 42; do
    gpu=$((1 + i % 3)); i=$((i+1)); tag=behcmp_${arm}_packed_slope
    out=$B/results/$tag/$m/s$SEED; mkdir -p $out
    CUDA_VISIBLE_DEVICES=$gpu setsid nohup $P -u tools/train.py --config configs/training/restim_${arm}_CoreFiLMShared_top10pc.json \
      --mouse $m --scans $SC --only-present-scans --seeds $SEED --data-path $B/trees/ours_slope/ --tag $tag \
      --behavior-components $BC --coordinate-source cell_motor_coordinates --out-dir $out \
      > $B/logs/${tag}_${m}_s$SEED.log 2>&1 < /dev/null &
    echo "$tag $m seed $SEED gpu $gpu pid $!"
  done; done
done
