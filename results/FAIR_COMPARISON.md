# Centralised against FedAvg, both arms tuned on an independent split

Run 2026-12-15 by `benchmarks/fair_comparison.py`.

## What this replaces

`benchmarks/oracle_diagnosis.py` reported the centralised reference recovering a
**1.33 dB** lead over FedAvg at lr = 3e-3. That figure carried a caveat written
into it at the time: **the centralised learning rate was selected on the test
set**, and FedAvg was given no comparable tuning budget. It was an upper bound
on the gap, not an estimate of it.

This run removes that bias:

1. **A validation set disjoint from the test set** (seed 7777 against 9999).
   Hyperparameters are chosen on validation; the test set is read once per arm,
   after selection.
2. **Equal tuning budgets.** Eight configurations per arm — four learning rates
   crossed with two settings — so neither arm wins by having been searched
   harder.
3. **Disjoint seed roles.** Tuning seed 0, evaluation seeds 100–103. Selecting
   on the seeds you then evaluate on is a smaller version of the same error and
   would survive an otherwise clean data split.

## Selection, on validation only

| arm | lr | setting | val NMSE (dB) |
|---|---:|---|---:|
| fedavg | 3e-4 | 1 local ep | −0.203 |
| fedavg | 3e-4 | 2 local ep | −0.681 |
| fedavg | 1e-3 | 1 local ep | −0.897 |
| fedavg | 1e-3 | 2 local ep | −1.686 |
| fedavg | 3e-3 | 1 local ep | −1.831 |
| **fedavg** | **3e-3** | **2 local ep** | **−2.964** ← selected |
| fedavg | 1e-2 | 1 local ep | −2.158 |
| fedavg | 1e-2 | 2 local ep | −2.696 |
| centralised | 3e-4 | 11 ep (step-matched) | −0.010 |
| centralised | 3e-4 | 50 ep (epoch-matched) | −1.168 |
| centralised | 1e-3 | 11 ep | −0.677 |
| centralised | 1e-3 | 50 ep | −2.077 |
| centralised | 3e-3 | 11 ep | −1.421 |
| centralised | 3e-3 | 50 ep | −3.151 |
| centralised | 1e-2 | 11 ep | −1.479 |
| **centralised** | **1e-2** | **50 ep** | **−3.922** ← selected |

## Result, on the test set, seeds disjoint from tuning

| seed | FedAvg | Centralised | difference |
|---:|---:|---:|---:|
| 100 | −2.999 | −3.702 | −0.703 |
| 101 | −3.346 | −3.909 | −0.564 |
| 102 | −2.839 | −3.576 | −0.737 |
| 103 | −3.048 | −3.223 | −0.175 |

| | |
|---|---:|
| FedAvg | **−3.058 ± 0.211 dB** |
| Centralised | **−3.603 ± 0.288 dB** |
| Paired difference (centralised − FedAvg) | **−0.544 dB** |
| 95 % bootstrap CI | **[−0.720, −0.307]** |

NMSE is a cost, so lower is better: the interval lies entirely below zero and
**the centralised arm is ahead by 0.544 dB**.

## What removing the bias cost the headline

| | gap |
|---|---:|
| Oracle diagnosis, centralised lr selected on the test set | 1.33 dB |
| **This run, both arms tuned on validation** | **0.544 dB** |

The biased figure was about 2.4× the fair one. The centralised arm is still
ahead, so the direction of the earlier finding survives; its size does not.

## Limitations, and one that cuts against the result reported here

**The centralised arm's selection sits at the grid boundary.** lr = 1e-2 is the
largest rate offered and it won; the optimum may lie beyond it. FedAvg's
selection is interior — lr = 3e-3 with 2 local epochs beat lr = 1e-2 with 2
local epochs (−2.964 against −2.696) — so its grid was wide enough and the
boundary problem is one-sided. Since the unbounded arm is the one that wins,
widening the grid would if anything **widen** the gap: 0.544 dB is more likely
an under-estimate of the centralised advantage than an over-estimate.

**One tuning seed.** Selection used seed 0 alone, so the chosen configuration
carries whatever noise that single draw contributed.
`benchmarks/selection_stability.py` exists to measure whether that misled the
choice, by evaluating several learning rates per arm on the test set — framed
explicitly as a diagnostic, never as a selection procedure, in the same way
`frix/selection.py` keeps a `peek` protocol so the bias can be measured rather
than argued about. **It has not yet been run under this configuration.** An
earlier run of it, under the misconfiguration described below, found the
validation selection agreeing with the test optimum for both arms.

**Four evaluation seeds.** Small. The interval is the result; the point estimate
is not.

**The centralised arm chose 50 epochs over 11 at every learning rate.** That is
consistent with the oracle diagnosis finding that step-matching to one client
path made the centralised arm *worse*: the arm was under-tuned, not
under-trained. Whether 50 epochs over the pool and 25 rounds × 2 local epochs
constitute equal compute is a definitional question this script does not settle
— it offers both and lets validation decide, and reports which was chosen.

**Synthetic CSI throughout.** This is the repository's channel simulator, not a
measured channel.

## A misconfiguration in the first run of this script, and how it was caught

The first run used `CODE_DIM = 32` and `BATCH_SIZE = 64` against
`benchmarks/compare.py`'s **64** and **32**, with `truncate_delay_bins` left at
its default rather than set explicitly. That is a different autoencoder trained
on different batches, so its figures could not be read next to the repository's
published ones — and they were initially reported as though they could.

It was caught by a discrepancy that did not add up: FedAvg at lr = 1e-3 with 2
local epochs measured −0.894 dB in that run against the −2.54 dB that
`compare.py` reports for the same nominal settings. A 1.65 dB gap with a seed
standard deviation of 0.088 is not sampling noise, so it was traced rather than
explained away.

The constants now match `compare.py` exactly, and the file carries a comment
saying why they must.

Numbers from the superseded run, kept so the correction is checkable: FedAvg
−1.686 ± 0.102, centralised −1.802 ± 0.082, paired difference −0.115 dB,
95 % CI [−0.200, −0.030].

Raw output: `results/fair_comparison.json`.
