<!-- starter-top:start -->
# Raising Muon's Momentum Needs Only a Small Learning-Rate Cut

**Paper starter** · LLM training: learning rate, Muon, schedules · no GPU needed · reproduce check: 12 runs of about 10 s each on a laptop CPU

![Main result](figs/fig1_main.png)

**Question:** How does Muon's best learning rate change with momentum, and does lr x 1/(1 - momentum) stay fixed?

**Result:** Raising momentum from 0.5 to 0.95 grows the momentum memory 1/(1-b) 10x, but the best learning rate falls only 1.4x in short fresh runs (2.1x in 3-layer runs of up to 8,192 steps, 1.15x in warm starts), so the SGD rule lr/(1-b) fixed is far off.

[Read the paper (PDF)](PAPER.pdf) · [Next experiments](direction/IDEAS.md) · [Closest papers](direction/LITERATURE.md) · [Baselines](baselines/README.md)

## Take this starter

Click **Fork** at the top right. The copy is yours to run, change and write up. [See who else is working on it](https://github.com/vukrosic/momentum-lr-conf-starter/forks).

## Start in 60 seconds

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/vukrosic/momentum-lr-conf-starter?quickstart=1)

This opens the repo in your browser with everything installed. Then run `./reproduce.sh` in the terminal.

On your own computer:

```bash
git clone https://github.com/vukrosic/momentum-lr-conf-starter
cd momentum-lr-conf-starter
pip install -r requirements-train.txt
./reproduce.sh
```

The first run downloads one FineWeb-Edu shard (about 95 MB) once and builds the token files. If the download stops, run it again: it resumes where it stopped.

## Your first experiment

Each run below takes under 10 s on one CPU core. Base command (add the flags listed):

    python3 testbed/train.py --data data/fineweb_v1024 --d 32 --layers 2 --heads 1 --seq 64 --eval_tokens 32768 --nesterov 1 --out runs/new.jsonl

**Adam on every layer.** Does Adam's best learning rate move with beta1 the same way? If Adam also gives p near 0.1, the small exponent comes from the normalized update, not from orthogonalization. Needs a flag in the testbed that puts block matrices on Adam; sweep --lr at --momentum 0.5, 0.8, 0.9, 0.95 with --batch 4 --steps 200.

Write down which result you expect before you run it. More questions: [direction/IDEAS.md](direction/IDEAS.md).

## Paste this into your AI

```text
I am working on the research starter in this repo: "Raising Muon's Momentum Needs Only a Small Learning-Rate Cut".
1. Read README.md, PAPER.md, direction/DIRECTION.md and direction/IDEAS.md.
2. Run ./reproduce.sh and check that every run matches its expected result. If one does not, stop and tell me.
3. Explain the main result to me in 3 plain sentences and show the main table.
4. Take question 1 from direction/IDEAS.md. Before running anything, write down which result would support it and which would reject it.
5. Run it on CPU, each run 10 seconds or less. Save the rows to runs/ideas.jsonl. Do not change the settings that grid.jsonl uses.
6. Show me the new numbers next to the paper's numbers in one table, and tell me in one sentence what we learned.
```

## About this starter

<!-- starter-top:end -->
Raising Muon's momentum from 0.5 to 0.95 grows the momentum memory 1/(1-b) 10x, but the best learning rate falls only 1.4x in short fresh runs (2.1x in 3-layer runs of up to 8,192 steps), so the SGD rule "lr/(1-b) fixed" overshoots badly; the exponent grows with run length. Paper: PAPER.pdf (source PAPER.md).

| Path | What it is |
|---|---|
| testbed/ | Decoder-only transformer (RMSNorm, RoPE, QK-norm, SwiGLU, untied head), Muon on block matrices, Adam on embeddings, head and norms; the momentum and Nesterov settings apply to Muon; each run appends one JSON row. |
| data/ | FineWeb-Edu token files, 1,024-token BPE (built by testbed/prepare_data). |
| runs/reused_runs | 3,014 reused runs from the muon-momentum starter: learning-rate sweeps at momentum 0-0.99, fresh and warm-started, widths 8-64, 8-8,192 steps. |
| runs/new | 38 new runs: momentum 0.975 and 0.99 at width 32, 9 learning rates each, plus 2 checks against reused runs. |
| runs/summary, runs/p_vs_steps | Best learning rate per momentum and setting, fitted exponents, rule scores and the held-out steps-rule test. |
| analysis/ | analyze (best learning rates, exponents, rule scores), p_vs_steps (steps rule and held-out test), figs (figures), lr_vs_mom (one line per setting), run_grid and check_repro. |
| baselines/README.md | The 5 published rules for moving the learning rate with momentum, and their scores. |
| direction/ | DIRECTION.md, IDEAS.md (open questions with commands), LITERATURE.md (closest papers). |
| reproduce.sh | Reruns 12 runs of the best-learning-rate cells at momentum 0.9, 0.975 and 0.99 (4-9 s each on one CPU core) and checks each loss against the grid file. |

To use it: install requirements-train.txt, run reproduce.sh, then run the analyze, p_vs_steps and figs scripts in analysis/ in that order; paper/build_pdf turns PAPER.md into PAPER.pdf.

Small scale: 18.5k-291k parameters, 8-8,192-step runs, CPU only, one learning rate shared by the Muon and Adam parts, no GPU check.

<!-- starter-footer:start -->

## Talk to others working on it

- Free AI researcher Discord: https://discord.gg/6AbXGpKTwN
- AI Research School on Skool: https://www.skool.com/become-ai-researcher-2669

<!-- starter-footer:end -->
