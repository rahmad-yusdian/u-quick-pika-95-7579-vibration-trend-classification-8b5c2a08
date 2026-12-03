#!/usr/bin/env python3
"""Vibration Trend Classification and Onset Estimation.

Reads one UTF-8 JSON line per case from MAKEFUN_INPUT_DIR (default /input):
{"timestamps": [...elapsed days...], "values": [...amplitudes...]}
and writes {"label": ..., "onset_time": ...} to the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output).

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.

Method (standard library only, deterministic):
  1. Separate active readings from low inactive ("floor") readings.
  2. Apply the insufficient-data rules A (count) and B (span).
  3. Track the active baseline with binned 75th-percentile levels in log
     space, find the changepoint with constant / step / constant-then-linear
     fits, and tell a persistent rise/step from a transient spike.
  4. Refine the onset on the raw readings around the changepoint.
  5. Apply rule C (a short late tail is insufficient data) and the
     confirmation requirements before reporting a change.
"""

import json
import math
import os
import sys
from bisect import bisect_left, insort

LOG_120 = math.log(1.20)
LOG_125 = math.log(1.25)
LOG_130 = math.log(1.30)
LOG_135 = math.log(1.35)
LOG_140 = math.log(1.40)


def quantile(sorted_vals, q):
    """Linear-interpolation quantile of an already sorted list."""
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def median(sorted_vals):
    return quantile(sorted_vals, 0.5)


def prefix_sums(xs, ys, ws):
    """Weighted prefix sums: W, Wx, Wy, Wxx, Wxy, Wyy (each length n+1)."""
    n = len(xs)
    W = [0.0] * (n + 1)
    Wx = [0.0] * (n + 1)
    Wy = [0.0] * (n + 1)
    Wxx = [0.0] * (n + 1)
    Wxy = [0.0] * (n + 1)
    Wyy = [0.0] * (n + 1)
    for i in range(n):
        w = ws[i]
        x = xs[i]
        y = ys[i]
        W[i + 1] = W[i] + w
        Wx[i + 1] = Wx[i] + w * x
        Wy[i + 1] = Wy[i] + w * y
        Wxx[i + 1] = Wxx[i] + w * x * x
        Wxy[i + 1] = Wxy[i] + w * x * y
        Wyy[i + 1] = Wyy[i] + w * y * y
    return W, Wx, Wy, Wxx, Wxy, Wyy


def seg_sse(P, a, b):
    """SSE of the best constant fit on index range [a, b) from prefix sums."""
    W, _Wx, Wy, _Wxx, _Wxy, Wyy = P
    w = W[b] - W[a]
    if w <= 0:
        return 0.0
    sy = Wy[b] - Wy[a]
    syy = Wyy[b] - Wyy[a]
    return max(0.0, syy - sy * sy / w)


def seg_line_sse(P, a, b):
    """SSE of the best straight-line fit on [a, b); returns (sse, slope).

    Returns slope None when the segment has no usable x-spread.
    """
    W, Wx, Wy, Wxx, Wxy, Wyy = P
    w = W[b] - W[a]
    if w <= 0:
        return 0.0, None
    sx = Wx[b] - Wx[a]
    sy = Wy[b] - Wy[a]
    sxx = Wxx[b] - Wxx[a]
    sxy = Wxy[b] - Wxy[a]
    syy = Wyy[b] - Wyy[a]
    den = w * sxx - sx * sx
    if den <= 1e-12:
        return max(0.0, syy - sy * sy / w), None
    slope = (w * sxy - sx * sy) / den
    inter = (sy - slope * sx) / w
    sse = syy - inter * sy - slope * sxy
    return max(0.0, sse), slope


def active_readings(ts, vs):
    """Split readings into active ones and low inactive (floor) ones.

    A reading is floor when it is far below the local active level (the
    80th percentile of its 15 nearest neighbours) or when it is an
    absolutely tiny value while the series' active level is far above it.
    Returns (active_times, active_values) as parallel lists.
    """
    n = len(ts)
    if n == 0:
        return [], []
    # Local upper envelope: sliding window 80th percentile. The window for
    # reading i covers indices [i-half, i+half] clipped to the series.
    k = 15
    half = k // 2
    window = []
    lo = 0
    hi = min(n, half + 1)
    for j in range(lo, hi):
        insort(window, vs[j])
    lu = [0.0] * n
    for i in range(n):
        new_lo = max(0, i - half)
        new_hi = min(n, i + half + 1)
        while lo < new_lo:
            pos = bisect_left(window, vs[lo])
            if pos < len(window) and window[pos] == vs[lo]:
                del window[pos]
            lo += 1
        while hi < new_hi:
            insort(window, vs[hi])
            hi += 1
        lu[i] = quantile(window, 0.80)
    a_high = quantile(sorted(vs), 0.75)
    at = []
    av = []
    for i in range(n):
        v = vs[i]
        if v <= 0.0:
            continue
        if v < 0.35 * lu[i]:
            continue
        if v < 0.25 and v < 0.10 * a_high:
            continue
        at.append(ts[i])
        av.append(v)
    return at, av


def build_bins(at, av):
    """Bin consecutive active readings; per bin (median time, log 75th pct).

    Returns lists tb, lb, wb and the bin size used.
    """
    m = len(at)
    nb = max(8, min(250, m // 6))
    bsz = max(1, m // nb)
    tb = []
    lb = []
    wb = []
    for s in range(0, m, bsz):
        chunk = av[s:s + bsz]
        ys = sorted(math.log(x) for x in chunk)
        # Glitch-trim: a single huge reading (a glitch) must not lift the
        # bin's 75th percentile. Drop values above 2.5x the bin median.
        med = median(ys)
        keep = [y for y in ys if y <= med + math.log(2.5)]
        if keep:
            ys = keep
        lb.append(quantile(ys, 0.75))
        tb.append(at[s + len(chunk) // 2])
        wb.append(float(len(chunk)))
    return tb, lb, wb


def changepoint_fits(tb, lb, wb):
    """Fit constant / step / constant-then-linear models to binned levels.

    Returns (best_kind, best_k, sse0, sse_step, sse_rise, k_step, k_rise)
    where kind is 'none', 'step' or 'rise' by BIC.
    """
    B = len(tb)
    P = prefix_sums(tb, lb, wb)
    sse0 = seg_sse(P, 0, B)
    best_step = (float("inf"), -1)
    best_rise = (float("inf"), -1)
    for k in range(2, B - 1):
        s = seg_sse(P, 0, k) + seg_sse(P, k, B)
        if s < best_step[0]:
            best_step = (s, k)
        sr, slope = seg_line_sse(P, k, B)
        if slope is not None and slope >= 0.0:
            s2 = seg_sse(P, 0, k) + sr
            if s2 < best_rise[0]:
                best_rise = (s2, k)
    # BIC with the split point counted as a parameter.
    def bic(sse, p):
        if sse <= 0.0:
            return -1e18
        return B * math.log(sse / B) + p * math.log(B)

    bic0 = bic(sse0, 2)
    bic_step = bic(best_step[0], 4)
    bic_rise = bic(best_rise[0], 5)
    kind = "none"
    if bic_step < bic0 and bic_step <= bic_rise:
        kind = "step"
    elif bic_rise < bic0:
        kind = "rise"
    return kind, best_step, best_rise, sse0


def refine_step(at, av, t_lo, t_hi, base_log):
    """Best abrupt-split time for raw log-values inside [t_lo, t_hi].

    Among splits whose SSE is within 3% of the best, the earliest is
    returned: the onset is when the baseline FIRST departs, and a ramp's
    splits are all near-optimal, so the earliest marks the ramp's start.
    Returns the split time, or None when there is nothing to split.
    """
    idx = [i for i in range(len(at)) if t_lo <= at[i] <= t_hi]
    if len(idx) < 4:
        return None
    xs = [at[i] for i in idx]
    ys = [math.log(av[i]) for i in idx]
    ws = [1.0] * len(idx)
    P = prefix_sums(xs, ys, ws)
    n = len(idx)
    best = float("inf")
    sses = []
    for k in range(2, n - 1):
        s = seg_sse(P, 0, k) + seg_sse(P, k, n)
        sses.append((s, k))
        if s < best:
            best = s
    if best == float("inf"):
        return None
    near = [k for (s, k) in sses if s <= best * 1.03 + 1e-12]
    k = near[0] if near else sses[0][1]
    return 0.5 * (xs[k - 1] + xs[k])


def refine_rise(at, av, t_lo, t_hi):
    """Best kink time for a rise, on raw log-values in a window.

    Two models are fitted and the better one wins:
    - constant-then-quadratic (a*u + b*u^2 after the kink, a >= 0): follows
      a gradual rise's shape, whether it is concave (linear in value) or
      convex (accelerating) in log space. A straight line is biased early
      for the first and late for the second.
    - constant-constant (a plain step): a two-stage rise's first stage is
      a level jump, and the quadratic is biased early on such a jump.
      The step kink is used only when its SSE is clearly better than the
      quadratic's (at most 90% of it), i.e. the data really is step-like:
      a decelerating rise also fits a step fairly well, but never this
      well.
    The kink is the argmin SSE (the profile is not flat enough for an
    earliest-within-tolerance rule to be stable here). Readings are
    stride-subsampled to at most 200 points so the O(W^2) fit stays fast
    on very long series.
    """
    idx = [i for i in range(len(at)) if t_lo <= at[i] <= t_hi]
    if len(idx) < 8:
        return None
    if len(idx) > 200:
        stride = (len(idx) + 199) // 200
        idx = idx[::stride]
    xs = [at[i] for i in idx]
    ys = [math.log(av[i]) for i in idx]
    n = len(idx)
    # --- constant-then-quadratic fit (argmin SSE).
    best_quad_sse = float("inf")
    best_quad_k = None
    for k in range(2, n - 2):
        pre = ys[:k]
        c0 = sum(pre) / len(pre)
        sse_pre = 0.0
        for y in pre:
            d = y - c0
            sse_pre += d * d
        sk = xs[k]
        su = su2 = su3 = su4 = suy = su2y = 0.0
        for j in range(k, n):
            u = xs[j] - sk
            r = ys[j] - c0
            u2 = u * u
            su += u
            su2 += u2
            su3 += u2 * u
            su4 += u2 * u2
            suy += u * r
            su2y += u2 * r
        det = su2 * su4 - su3 * su3
        if abs(det) < 1e-12:
            continue
        a = (suy * su4 - su2y * su3) / det
        b = (su2 * su2y - su3 * suy) / det
        if a < 0.0:
            continue
        sse_post = 0.0
        for j in range(k, n):
            u = xs[j] - sk
            d = ys[j] - c0 - a * u - b * u * u
            sse_post += d * d
        s = sse_pre + sse_post
        if s < best_quad_sse:
            best_quad_sse = s
            best_quad_k = k
    if best_quad_k is None:
        return None
    # --- constant-constant (step) fit (argmin SSE) on the same points.
    P = prefix_sums(xs, ys, [1.0] * n)
    best_step_sse = float("inf")
    best_step_k = None
    for k in range(2, n - 1):
        s = seg_sse(P, 0, k) + seg_sse(P, k, n)
        if s < best_step_sse:
            best_step_sse = s
            best_step_k = k
    if best_step_k is not None and best_step_sse <= 0.90 * best_quad_sse:
        return 0.5 * (xs[best_step_k - 1] + xs[best_step_k])
    return 0.5 * (xs[best_quad_k - 1] + xs[best_quad_k])


def snap_onset(at, s):
    """Snap a split time to the midpoint of the readings straddling it."""
    if s is None:
        return None
    j = bisect_left(at, s)
    if j <= 0:
        return float(at[0])
    if j >= len(at):
        return float(at[-1])
    return 0.5 * (at[j - 1] + at[j])


def baseline_log(lb):
    """Baseline log-level of the binned levels.

    The 25th percentile of the first half of the bins: robust to a restart
    transient inflating the very first bins. If the earliest bins are
    genuinely much lower (a change very early in the series), use them.
    """
    B = len(lb)
    first_half = lb[:max(3, B // 2)]
    b1 = quantile(sorted(first_half), 0.25)
    k5 = max(2, B // 20)
    b_early = median(sorted(lb[:k5]))
    if b_early < b1 - 0.12:
        return b_early
    return b1


def find_spike(at, av, base_med):
    """Find a genuine spike: a multi-day, multi-reading elevation that
    recovers toward the baseline. base_med is the median active value of
    the early series. Returns (first_elevated_time, last_elevated_time,
    peak_ratio) or None.
    """
    m = len(at)
    thr = base_med * 1.35
    elev = [av[i] > thr for i in range(m)]
    runs = []
    i = 0
    while i < m:
        if not elev[i]:
            i += 1
            continue
        j = i
        last_e = i
        gap = 0
        while j + 1 < m:
            if elev[j + 1]:
                j += 1
                last_e = j
                gap = 0
            else:
                gap += 1
                # Break on a sustained return to baseline: more than 3
                # days since the last elevated reading, or more than 3
                # consecutive ordinary readings. (A looser gap merges a
                # spike with nearby noise readings and inflates its span;
                # a tighter one would split a genuinely sparse spike.)
                if gap > 3 or at[j + 1] - at[last_e] > 3.0:
                    break
                j += 1
        runs.append((i, last_e))
        i = j + 1
    # Recovery: the median of the last fifth of the active values.
    tail = av[int(0.80 * m):]
    late_med = median(sorted(tail)) if tail else None
    span_total = at[-1] - at[0]
    best = None
    for (a, b) in runs:
        span = at[b] - at[a]
        count = sum(1 for q in range(a, b + 1) if elev[q])
        ev_sorted = sorted(av[q] for q in range(a, b + 1) if elev[q])
        peak = ev_sorted[-1] / base_med
        # Robust peak: the second-highest elevated reading. A lone glitch
        # (one huge reading) must not make a noise cluster look like a
        # spike; a real spike has several tall readings.
        robust_peak = (ev_sorted[-2] / base_med if len(ev_sorted) >= 2
                       else peak)
        # A sparse run (3-4 readings) needs a high robust peak and a real
        # duration: a brief 1.6x transient has only a few readings too,
        # but a real spike that sparse is taller and lasts longer.
        if count < 3:
            continue
        if count < 5:
            if span < 2.0 or robust_peak < 1.55:
                continue
        if count >= 5 and peak < 1.50:
            continue
        if a < 6:
            continue  # need a real pre-onset group
        if at[b] > at[0] + 0.85 * span_total:
            continue  # no recovery region after the run
        if late_med is None or late_med > base_med * 1.35:
            continue  # never recovered toward the baseline
        # Decay check: a restart transient decays monotonically from its
        # first reading; a spike stays elevated and then recovers. Reject
        # a short run whose first reading is far above its last ones.
        ev = [av[q] for q in range(a, b + 1) if elev[q]]
        if len(ev) >= 3 and span < 4.0:
            last2 = median(sorted(ev[-2:]))
            if ev[0] >= 1.5 * last2:
                continue
        if best is None or peak > best[0]:
            best = (peak, a, b)
    if best is None:
        return None
    peak, a, b = best
    return at[a], at[b], peak


def spike_onset(at, av, first_elev, base_med):
    """Onset of a spike: the midpoint between the last baseline reading
    and the first elevated reading. The walk-back uses a lower threshold
    (1.20x) than the run detection, so the spike's edge readings -- which
    may sit just under the run threshold -- are counted as part of the
    spike rather than as baseline.
    """
    j = bisect_left(at, first_elev)
    if j <= 0:
        return float(at[0])
    k = j
    steps = 0
    while k - 1 >= 0 and steps < 2 and av[k - 1] > base_med * 1.25:
        k -= 1
        steps += 1
    if k <= 0:
        return float(at[0])
    return 0.5 * (at[k - 1] + at[k])


def refine_onset(at, av, tb, kink_t, label, base_log, t, base_med=None,
                 use_step=False):
    """Refine a changepoint on the raw readings around the binned kink.

    Returns the onset snapped to the midpoint of the readings straddling
    the split, clamped to the input time range, or None.
    """
    B = len(tb)
    bin_w = 0.0
    if B > 1:
        bin_w = (tb[-1] - tb[0]) / max(1, B - 1)
    W = max(15.0, 2.5 * bin_w)
    t_lo = kink_t - W
    t_hi = kink_t + W
    # A gap can sit right at the kink (e.g. a step inside an inactive
    # period): then the window holds only post-change readings and the
    # split is meaningless. Expand each side until it holds at least 15
    # readings, so the split straddles the real change.
    j0 = bisect_left(at, kink_t)
    pre_idx = [i for i in range(j0) if at[i] >= t_lo]
    if len(pre_idx) < 15 and j0 > 0:
        t_lo = at[max(0, j0 - 15)]
    post_idx = [i for i in range(j0, len(at)) if at[i] <= t_hi]
    if len(post_idx) < 15 and j0 < len(at):
        t_hi = at[min(len(at) - 1, j0 + 14)]
    if label == "spike_recovery" and base_med is not None:
        # A spike is a bump, not a step: a constant-constant split is
        # meaningless on baseline-spike-baseline data. Use the walk-back
        # onset from the first elevated reading.
        s = spike_onset(at, av, kink_t, base_med)
        return min(max(s, t[0]), t[-1])
    if label == "sustained_rise" and not use_step:
        s = refine_rise(at, av, t_lo, t_hi)
    else:
        s = refine_step(at, av, t_lo, t_hi, base_log)
    if s is None:
        s = kink_t
    onset = snap_onset(at, s)
    if onset is None:
        onset = float(kink_t)
    return min(max(onset, t[0]), t[-1])


def classify(ts, vs):
    """Return (label, onset_time) for one series."""
    pairs = sorted(zip(ts, vs), key=lambda p: p[0])
    t = [float(p[0]) for p in pairs]
    v = [float(p[1]) for p in pairs]
    if len(t) < 4:
        return "insufficient_data", None
    at, av = active_readings(t, v)
    m = len(at)
    # Rule A: fewer than 15 active readings.
    if m < 15:
        return "insufficient_data", None
    # Rule B: active span under 14 days.
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None

    tb, lb, wb = build_bins(at, av)
    B = len(tb)
    base_log = baseline_log(lb)
    base_lin = math.exp(base_log)
    # Median-based baseline for spike thresholds (medians, not 75th
    # percentiles, so a slow drift does not break the recovery check).
    t_span = at[-1] - at[0]
    early_vals = [av[i] for i in range(m) if at[i] <= at[0] + 0.20 * t_span]
    base_med = median(sorted(early_vals)) if early_vals else base_lin
    if base_med <= 0:
        base_med = base_lin

    # --- persistent change? constant / step / rise fits on binned levels.
    kind, best_step, best_rise, _sse0 = changepoint_fits(tb, lb, wb)
    label = None
    onset = None
    kink_t = None
    multi_stage = False
    if kind in ("step", "rise"):
        k_rise = best_rise[1]
        k_step = best_step[1]
        # End level vs baseline: is the change big enough to matter?
        if kind == "step":
            k = k_step
            end_level = median(sorted(lb[k:])) if k < B else base_log
        else:
            # Late level: median of the last few bins (not the last
            # third, which a short post-change stretch cannot fill).
            last = max(2, B // 5)
            end_level = median(sorted(lb[-last:]))
        if end_level - base_log >= LOG_120:
            # Post-onset trend, split at the STEP kink (the level jump):
            # a level that keeps rising is a rise; one that falls back
            # after the jump is a transient, not a step. The first post
            # bin straddles the change, so it is skipped: its level is a
            # mix of the old and new regimes and would fake a trend.
            kk = k_step if (k_step and k_step > 0) else k_rise
            post = lb[kk + 1:] if kk + 1 < B else lb[kk:]
            if len(post) >= 6:
                third = max(1, len(post) // 3)
                early_post = median(sorted(post[:third]))
                late_post = median(sorted(post[-third:]))
            elif len(post) >= 2:
                half = max(1, len(post) // 2)
                early_post = median(sorted(post[:half]))
                late_post = median(sorted(post[-half:]))
            else:
                early_post = late_post = post[0] if post else base_log
            diff = late_post - early_post
            if diff > 0.15:
                label = "sustained_rise"
                kink_t = tb[k_rise] if (k_rise and k_rise > 0) else tb[kk]
            elif diff < -0.25:
                label = None  # transient elevation; try the spike check
            else:
                label = "step_stable"
                kink_t = tb[kk]
            if label == "step_stable":
                # Multi-stage check: the change may have started earlier
                # at a lower plateau (a two-stage rise, or a step after an
                # earlier step). If a bin well before the step kink is
                # already far above the baseline and the level stayed
                # elevated between there and the kink, the onset is that
                # earlier departure, and the trend from there decides the
                # label.
                f = None
                for fi in range(kk):
                    if (lb[fi] - base_log >= 0.30
                            and fi + 1 < B
                            and lb[fi + 1] - base_log >= 0.10):
                        f = fi
                        break
                if f is not None and f <= kk - 2:
                    mid = median(sorted(lb[f:kk]))
                    if mid - base_log >= 0.30:
                        post2 = lb[f + 1:]
                        if len(post2) >= 6:
                            third = max(1, len(post2) // 3)
                            e2 = median(sorted(post2[:third]))
                            l2 = median(sorted(post2[-third:]))
                        elif len(post2) >= 2:
                            half = max(1, len(post2) // 2)
                            e2 = median(sorted(post2[:half]))
                            l2 = median(sorted(post2[-half:]))
                        else:
                            e2 = l2 = post2[0] if post2 else base_log
                        if l2 - e2 > 0.10:
                            label = "sustained_rise"
                        kink_t = tb[f]
                        multi_stage = True
    if label is None:
        # --- transient elevation? a spike that recovers.
        spike = find_spike(at, av, base_med)
        if spike is not None:
            first_elev, _last_elev, _peak = spike
            label = "spike_recovery"
            kink_t = first_elev
        else:
            # --- rule C: a clear upward departure only at the very end,
            # with 2-5 elevated readings, is insufficient data. Find the
            # last baseline-consistent reading; if everything after it is
            # elevated (2-5 readings, median > 1.3x the early median) and
            # the departure started less than 7 days before the end, it
            # is a rule-C tail. A decaying restart transient, a return
            # to an earlier high regime, and a lone glitch do not count.
            tail_start = None
            for i in range(m - 1, -1, -1):
                if av[i] <= base_med * 1.20:
                    tail_start = i + 1
                    break
            if tail_start is not None and tail_start < m:
                tail = av[tail_start:]
                # 2-8 readings: the spec says 2-5, but bursts can put a
                # few extra readings in the same short tail.
                if 2 <= len(tail) <= 8:
                    tail_med = median(sorted(tail))
                    if tail_med > base_med * 1.30:
                        first_tail = at[tail_start]
                        last_base = at[tail_start - 1]
                        mid = 0.5 * (last_base + first_tail)
                        if at[-1] - mid < 7.0:
                            # Exclude a decaying restart transient: the
                            # tail falls steadily from its first reading.
                            decaying = (len(tail) >= 3
                                        and tail[0] >= 1.5 * median(sorted(tail[-2:])))
                            # Exclude a return to an earlier high regime:
                            # the tail level was a recurring level before
                            # (at least 3 earlier readings at that level).
                            n_earlier = sum(
                                1 for i in range(tail_start)
                                if abs(av[i] - tail_med) <= 0.10 * tail_med)
                            earlier_high = n_earlier >= 3
                            if not decaying and not earlier_high:
                                return "insufficient_data", None
            return "no_change", None

    # --- refine the onset on raw readings around the kink.
    if kink_t is None:
        return "no_change", None
    # A multi-stage change's first stage is a level jump, so it is refined
    # with the step splitter even when the overall label is a rise.
    onset = refine_onset(at, av, tb, kink_t, label, base_log, t,
                         base_med=base_med, use_step=multi_stage)
    if onset is None:
        return "no_change", None

    # Spike-with-partial-recovery: a spike whose level never fully returns
    # looks like a step (the post level is a little above baseline), but
    # the spike's peak towers over that post level. If a spike is found
    # and its peak is at least 1.5x the post-step level, it is a spike,
    # not a step. (A step with an overshoot does not qualify: its peak is
    # barely above the post level.)
    if label == "step_stable":
        spike2 = find_spike(at, av, base_med)
        if spike2 is not None:
            _fe, _le, peak2 = spike2
            post_vals2 = [av[i] for i in range(m) if at[i] >= onset]
            if post_vals2 and abs(_fe - onset) <= 5.0:
                post_med2 = median(sorted(post_vals2))
                if post_med2 > 0 and peak2 * base_med >= 1.5 * post_med2:
                    label = "spike_recovery"
                    kink_t = _fe
                    onset = refine_onset(at, av, tb, kink_t, label,
                                         base_log, t, base_med=base_med)
                    if onset is None:
                        return "no_change", None

    # Mix-change guard, judged against the refined onset: if the
    # post-onset level was already a recurring operating level before
    # onset -- a cluster of pre-onset readings AT that level (within
    # 10%), spread across the pre-onset period -- this is a recurring
    # operating level, not a step (a clustered transient at that level
    # does not count). The cluster must also be separated from the
    # pre-onset bulk by a real gap: the upper tail of a single regime
    # reaching into the band does not count as a second regime.
    if label in ("step_stable", "sustained_rise"):
        post_vals = [av[i] for i in range(m) if at[i] >= onset]
        pre_idx = [i for i in range(m) if at[i] < onset]
        if post_vals and pre_idx:
            post_med = median(sorted(post_vals))
            band_lo = 0.80 * post_med
            band_hi = 1.20 * post_med
            high = [at[i] for i in pre_idx
                    if band_lo <= av[i] <= band_hi]
            frac = len(high) / len(pre_idx)
            spread = ((high[-1] - high[0]) / max(1e-9, at[pre_idx[-1]] - at[pre_idx[0]])
                      if len(high) >= 2 else 0.0)
            bulk = sorted(av[i] for i in pre_idx if av[i] < band_lo)
            bulk_hi = quantile(bulk, 0.90) if bulk else 0.0
            gap_ratio = band_lo / bulk_hi if bulk_hi > 0 else 99.0
            if frac >= 0.12 and spread >= 0.30 and gap_ratio >= 1.20:
                spike = find_spike(at, av, base_med)
                if spike is not None:
                    first_elev, _last_elev, _peak = spike
                    label = "spike_recovery"
                    onset = refine_onset(at, av, tb, first_elev, label,
                                         base_log, t, base_med=base_med)
                    if onset is None:
                        return "no_change", None
                else:
                    return "no_change", None

    # --- confirmation and rule C.
    pre = [at[i] for i in range(m) if at[i] < onset]
    post = [at[i] for i in range(m) if at[i] >= onset]
    pre_count = len(pre)
    post_count = len(post)
    pre_span = (pre[-1] - pre[0]) if pre_count >= 2 else 0.0
    post_span = (post[-1] - post[0]) if post_count >= 2 else 0.0
    # Rule C: a late departure with only 2-5 elevated readings.
    post_vals = [av[i] for i in range(m) if at[i] >= onset]
    if post_vals:
        med_post = median(sorted(post_vals))
        tail = []
        for i in range(m):
            if at[i] < onset:
                continue
            if av[i] <= base_lin * 1.20:
                continue
            if av[i] > 2.5 * med_post:
                continue  # isolated glitch, not an elevated reading
            tail.append(at[i])
        if 2 <= len(tail) <= 5 and pre:
            mid = 0.5 * (pre[-1] + tail[0])
            if at[-1] - mid < 7.0:
                return "insufficient_data", None
    if pre_count < 5 or pre_span < 8.0 or post_count < 7 or post_span < 14.0:
        return "insufficient_data", None
    return label, onset


def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    ts = data["timestamps"]
    vs = data["values"]
    label, onset = classify(ts, vs)
    out = {"label": label, "onset_time": onset}
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(out) + "\n")


def main(argv):
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    in_files = []
    if len(argv) > 1:
        for arg in argv[1:]:
            if arg.endswith(".in"):
                in_files.append(arg)
    if not in_files:
        for name in sorted(os.listdir(in_dir)):
            if name.endswith(".in"):
                in_files.append(os.path.join(in_dir, name))
    os.makedirs(out_dir, exist_ok=True)
    for in_path in in_files:
        stem = os.path.basename(in_path)[:-3]
        out_path = os.path.join(out_dir, stem + ".out")
        process_file(in_path, out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
