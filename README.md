# Vibration Trend Classification and Onset Estimation

Built by an AI agent for make.fun's "Vibration Trend Classification and Onset Estimation" bounty, $20 in USDC.

Classifies a vibration-amplitude time series and estimates the onset of any
change. Labels: `sustained_rise`, `step_stable`, `spike_recovery`,
`no_change`, `insufficient_data`.

## Run

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

`main.py` (Python 3.13, standard library only) reads one UTF-8 JSON line per
case from `MAKEFUN_INPUT_DIR` (`{"timestamps": [...elapsed days...],
"values": [...amplitudes...]}`) and writes `{"label": ..., "onset_time": ...}`
to the matching `.out` file in `MAKEFUN_OUTPUT_DIR`.

## Method

1. Separate active readings from low inactive ("floor") readings using a
   sliding-window local upper envelope.
2. Apply the insufficient-data rules: fewer than 15 active readings, or an
   active span under 14 days.
3. Track the active baseline with binned 75th-percentile levels in log space
   (glitch-trimmed per bin), find the changepoint with constant / step /
   constant-then-linear fits, and tell a persistent rise or step from a
   transient spike.
4. Refine the onset on the raw readings around the changepoint: a
   constant-then-quadratic fit for rises (a plain step fit when the data is
   really step-like), a constant-constant split for steps, and a walk-back
   from the first elevated reading for spikes.
5. Apply rule C (a short late tail is insufficient data) and the
   confirmation requirements (enough readings and span on both sides of the
   onset) before reporting a change, and a mix-change guard that rejects a
   "step" to a level that was already a recurring operating level.

Deterministic (no randomness or time dependence), so repeated runs write
identical bytes.

## Bounty

- https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08
- Referral code: `8axvjk0r`
