# Open questions

Each run below takes under 10 s on one CPU core. Base command (add the flags listed):

    python3 testbed/train.py --data data/fineweb_v1024 --d 32 --layers 2 --heads 1 --seq 64 --eval_tokens 32768 --nesterov 1 --out runs/new.jsonl

1. **Adam on every layer.** Does Adam's best learning rate move with beta1 the same way? If Adam also gives p near 0.1, the small exponent comes from the normalized update, not from orthogonalization. Needs a flag in the testbed that puts block matrices on Adam; sweep --lr at --momentum 0.5, 0.8, 0.9, 0.95 with --batch 4 --steps 200.
2. **Separate the Adam learning rate.** The shared --lr also moves the Adam parts. Fix --emb_lr 0.02 --head_lr 0.02 --norm_lr 0.02 and sweep --lr at --momentum 0.5, 0.9, 0.95; if p stays near 0.14, the Adam parts do not hide a larger Muon exponent.
3. **Where does p reach 1?** Extend the steps rule: at width 32, --steps 400, 800, 1600 (the longest stays near 10 s with --batch 2), --momentum 0.5 to 0.95, 5 learning rates each. The rule predicts p = 0.35, 0.42, 0.50.
4. **Why is the curve flat above 0.95?** Sweep --momentum 0.95, 0.97, 0.98, 0.99, 0.995 at --batch 8 --steps 100 with --lr 0.005 to 0.04. A rise in best learning rate at 0.995 would point to the buffer averaging out noise faster than the step shrinks.
5. **Plain momentum vs Nesterov at high b.** Repeat idea 4 with --nesterov 0; plain momentum gave a lower p in 3-layer runs (0.22 vs 0.28).
6. **Batch size at fixed tokens.** Hold tokens fixed (--batch 2 --steps 400, --batch 8 --steps 100, --batch 32 --steps 25) and fit p each time; the SDE view says the exponent should depend on batch, the steps rule says on steps.
7. **Warm start depth.** Warm starts from the later checkpoints gave p near 0.03. Save checkpoints with --save after 50 to 1,000 base steps, then sweep --init over them and fit p against the checkpoint step.
8. **Weight decay.** Add --wd 0.1 and repeat idea 2's sweep; decay couples learning rate and momentum through the equilibrium weight norm.
