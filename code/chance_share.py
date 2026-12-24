import argparse
import numpy as np
import pandas as pd
import scipy.sparse as sp

WINDOW_S = 0.5
LEAD_WINDOWS = 8
GAP_WINDOWS = 4
MERGE_WINDOWS = 5
RUN_WINDOWS = 3
RUN_ZONE = 12
SINGLE_ZONE = 4
REFRACTORY = 5
EXACT_TIME = 13
CLOSE_TIME = 40
POSITION_STEPS = (4, 10, 40, None)
MIN_CONTROLS = 5
MAX_CONTROLS = 400
MAX_FIT = 30000
SEGMENT_PENALTY = 2.0
RULES = {"timely": "timely start of a merged delivery", "single_runs": "timely start of a single cue run", "three_windows_6s": "three consecutive cue windows within 6 s before onset", "single_window_2s": "one cue window within 2 s before onset"}


def thin(x, size):
    return x if len(x) <= size else x[np.linspace(0, len(x) - 1, size).astype(int)]


def hat_basis(x, knots):
    knots = np.asarray(knots, float)
    x = np.clip(np.asarray(x, float), knots[0], knots[-1])
    j = np.clip(np.searchsorted(knots, x, side="right") - 1, 0, len(knots) - 2)
    w = (x - knots[j]) / (knots[j + 1] - knots[j])
    i = np.arange(len(x))
    return sp.csr_matrix((np.r_[1 - w, w], (np.r_[i, i], np.r_[j, j + 1])), shape=(len(x), len(knots)))


def indicator(x):
    j = np.unique(x, return_inverse=True)[1]
    return sp.csr_matrix((np.ones(len(j)), (np.arange(len(j)), j)), shape=(len(j), j.max() + 1))


class Recording:
    def __init__(self, participant, segment, fog):
        self.participant = np.asarray(participant)
        self.fog = np.asarray(fog).astype(bool)
        self.n = len(self.fog)
        key = pd.Series(self.participant).astype(str) + "\t" + pd.Series(np.asarray(segment)).astype(str)
        self.segment = pd.factorize(key)[0]
        self.first = np.r_[True, self.segment[1:] != self.segment[:-1]]
        starts = np.flatnonzero(self.first)
        if len(np.unique(self.segment)) != len(starts):
            raise ValueError("rows of one segment must be consecutive")
        length = np.diff(np.r_[starts, self.n])
        self.start = np.repeat(starts, length)
        self.stop = np.repeat(starts + length, length)
        self.onsets = np.flatnonzero(self.fog & (self.first | ~np.r_[False, self.fog[:-1]]))


class Times:
    def __init__(self, rec, at):
        self.at = np.asarray(at, int)
        self.start = rec.start[self.at]
        last = np.maximum.accumulate(np.where(rec.fog, np.arange(rec.n), -1))[np.maximum(self.at - 1, 0)]
        self.previous_end = np.where((last >= self.start) & (self.at > self.start), last + 1, -1)
        back = self.at[:, None] - 1 - np.arange(LEAD_WINDOWS + GAP_WINDOWS)[None, :]
        self.back = np.where(back >= self.start[:, None], back, -1)


def run_triggers(rec, cue):
    raw = cue & np.r_[False, cue[:-1]] & np.r_[False, False, cue[:-2]] & (np.arange(rec.n) - rec.start >= RUN_WINDOWS - 1)
    out, free = np.zeros(rec.n, bool), -1
    for t in np.flatnonzero(raw):
        if t >= free or rec.start[t] > free - REFRACTORY:
            out[t], free = True, t + REFRACTORY
    return out


def credited(rec, times, cue, rule, triggers=None):
    if rule in ("timely", "single_runs"):
        on = np.where(times.back >= 0, cue[np.maximum(times.back, 0)], False)
        m = on.copy()
        if rule == "timely":
            width = on.shape[1]
            for i in range(width):
                for k in range(i + 2, min(i + MERGE_WINDOWS, width)):
                    m[:, i + 1:k] |= (on[:, i] & on[:, k])[:, None]
        length = np.cumprod(m, axis=1).sum(1)
        return on[:, 0] & (length >= 2) & (length <= LEAD_WINDOWS) & (times.at - length >= times.previous_end)
    low, high = np.maximum(times.start, times.previous_end), times.at - 1
    signal, zone = (triggers, RUN_ZONE) if rule == "three_windows_6s" else (cue, SINGLE_ZONE)
    total = np.r_[0, np.cumsum(signal)]
    begin = np.minimum(np.maximum(times.at - zone - 1, low), np.maximum(high, 0))
    return (high > low) & (total[np.maximum(high, 0)] - total[begin] > 0)


class ChanceReference:
    def __init__(self, participant, segment, fog, element=None, activity=None):
        rec = self.rec = Recording(participant, segment, fog)
        element = np.zeros(rec.n, int) if element is None else np.unique(np.asarray(element).astype(str), return_inverse=True)[1]
        index = np.arange(rec.n)
        everywhere = Times(rec, index)
        self.elapsed = index - np.maximum(everywhere.start, everywhere.previous_end)
        self.follows = everywhere.previous_end >= 0
        before = np.maximum(index - 1, rec.start)
        begins = rec.first | np.r_[True, element[1:] != element[:-1]]
        self.position = index - np.flatnonzero(begins)[np.cumsum(begins) - 1][before]
        self.element = element[before]
        share = (np.bincount(rec.segment, weights=rec.fog) / np.bincount(rec.segment))[rec.segment]
        self.has_fog = share > 0
        is_onset = np.isin(index, rec.onsets)
        following = np.minimum.accumulate(np.where(is_onset, index, 10 ** 9)[::-1])[::-1]
        usable = ~rec.fog & ~rec.first & ~((following < rec.stop) & (following - index <= LEAD_WINDOWS))
        self.pool = {p: np.flatnonzero(usable & (rec.participant == p)) for p in np.unique(rec.participant[rec.onsets])}
        self.steps = [(True, True, c) for c in POSITION_STEPS] + [(True, False, None)] + [(False, True, c) for c in POSITION_STEPS] + [(False, False, None)]
        found = [self.match(o) for o in rec.onsets]
        self.controls = np.array([len(c) for c, _ in found])
        self.status = np.array([s for _, s in found])
        self.matched = self.status == "matched"
        fit = thin(np.flatnonzero(usable), MAX_FIT)
        rows = np.repeat(np.arange(len(found)), self.controls)
        cols = np.concatenate([c for c, _ in found] + [np.zeros(0, int)]).astype(int)
        used = np.unique(np.r_[cols, fit])
        W = sp.csr_matrix((np.ones(len(rows)), (rows, np.searchsorted(used, cols))), shape=(len(found), len(used)))
        self.W = sp.diags(1 / np.maximum(self.controls, 1)) @ W
        X, penalty = self.design(before, element, activity, share)
        XF = X[fit]
        inverse = np.linalg.inv((XF.T @ XF).toarray() + np.diag(penalty))
        self.B = (X[rec.onsets] - self.W @ X[used]).toarray() * self.matched[:, None] @ inverse
        self.XF, self.fit = XF.T.tocsr(), np.searchsorted(used, fit)
        self.real, self.pseudo = Times(rec, rec.onsets), Times(rec, used)
        moments = np.flatnonzero(usable & (self.elapsed > 0))
        names, code = np.unique(rec.participant, return_inverse=True)
        self.moments, self.moment_participant, self.onset_participant, self.participants = moments, code[moments], code[rec.onsets], len(names)

    def match(self, onset):
        pool, a = self.pool[self.rec.participant[onset]], self.elapsed[onset]
        none = np.zeros(0, int)
        if a == 0:
            return none, "no window before onset"
        gap = np.abs(self.elapsed[pool] - a)
        if a <= CLOSE_TIME:
            c = pool[(gap == 0 if a <= EXACT_TIME else gap <= 4) & (self.follows[pool] == self.follows[onset])]
        else:
            c = pool[self.elapsed[pool] > CLOSE_TIME]
        same, distance = self.element[c] == self.element[onset], np.abs(self.position[c] - self.position[onset])
        for with_fog, same_element, tolerance in self.steps:
            m = (self.has_fog[c] | (not with_fog)) & (same | (not same_element)) & (True if tolerance is None else distance <= tolerance)
            if m.sum() >= MIN_CONTROLS:
                return thin(c[m], MAX_CONTROLS), "matched"
        wide = pool[gap <= 2] if a <= EXACT_TIME else pool[gap <= 10] if a <= CLOSE_TIME else pool[self.elapsed[pool] > CLOSE_TIME // 2]
        for c in (wide[(self.follows[wide] == self.follows[onset]) | (a > CLOSE_TIME)], wide):
            if len(c):
                return thin(c, MAX_CONTROLS), "matched"
        return none, "no control time"

    def design(self, before, element, activity, share):
        position_knots = (0, 3, 6, 9, 12, 16, 20, 26, 34, 48, 70, 100, 160, 239)
        elapsed = hat_basis(self.elapsed, (0, 1, 2, 3, 4, 5, 6, 8, 10, 13, 20, 40, 100, 400))
        blocks = [hat_basis(self.position, position_knots), sp.diags(self.follows.astype(float)) @ elapsed, sp.diags((~self.follows).astype(float)) @ elapsed, indicator(element[before]), indicator(self.rec.participant), indicator(self.rec.segment), hat_basis(share, (0, 0.05, 0.15, 0.3, 0.5, 1)), sp.csr_matrix((share > 0).astype(float)[:, None])]
        penalty = [1.0] * 5 + [SEGMENT_PENALTY] + [1.0] * 2
        if activity is not None:
            activity = np.unique(np.asarray(activity).astype(str), return_inverse=True)[1]
            begins = self.rec.first | np.r_[True, activity[1:] != activity[:-1]]
            elapsed = hat_basis((np.arange(self.rec.n) - np.flatnonzero(begins)[np.cumsum(begins) - 1])[before], position_knots)
            for v in np.unique(activity[before]):
                blocks.append(sp.diags((activity[before] == v).astype(float)) @ elapsed)
                penalty.append(1.0)
        return sp.hstack(blocks).tocsr(), np.concatenate([np.full(b.shape[1], p) for b, p in zip(blocks, penalty)])

    def general(self, cue, rule, triggers):
        rec, out = self.rec, np.zeros(len(self.rec.onsets))
        size = {"timely": LEAD_WINDOWS + GAP_WINDOWS, "single_runs": LEAD_WINDOWS + GAP_WINDOWS, "three_windows_6s": RUN_ZONE + 1, "single_window_2s": SINGLE_ZONE + 1}[rule]
        available, follows = np.minimum(self.elapsed[rec.onsets], size), self.follows[rec.onsets]
        t, elapsed = self.moments, self.elapsed[self.moments]
        if rule in ("timely", "single_runs"):
            times = Times(rec, t)
            on = np.where(times.back >= 0, cue[np.maximum(times.back, 0)], False)
            m = on.copy()
            if rule == "timely":
                for i in range(on.shape[1]):
                    for k in range(i + 2, min(i + MERGE_WINDOWS, on.shape[1])):
                        m[:, i + 1:k] |= (on[:, i] & on[:, k])[:, None]
            length = np.cumprod(m, axis=1).sum(1)
        else:
            total = np.r_[0, np.cumsum(triggers if rule == "three_windows_6s" else cue)]
        for v in np.unique(available[available > 0]):
            enough = elapsed >= v
            for after in (True, False):
                chosen = np.flatnonzero((available == v) & (follows == after))
                if len(chosen) == 0:
                    continue
                if rule in ("timely", "single_runs"):
                    lead = length if after else np.minimum(length, v)
                    y = on[:, 0] & (lead >= 2) & (lead <= LEAD_WINDOWS) & ((length <= v) | (not after))
                else:
                    y = total[np.maximum(t - 1, 0)] - total[np.maximum(t - v, 0)] > 0
                count = np.bincount(self.moment_participant[enough], minlength=self.participants)
                hits = np.bincount(self.moment_participant[enough], weights=y[enough].astype(float), minlength=self.participants)
                out[chosen] = np.where(count > 0, hits / np.maximum(count, 1), np.nan)[self.onset_participant[chosen]]
        return out

    def score(self, cue):
        cue = np.asarray(cue).astype(bool)
        triggers, out = run_triggers(self.rec, cue), {}
        for rule in RULES:
            own = credited(self.rec, self.real, cue, rule, triggers).astype(float)
            y = credited(self.rec, self.pseudo, cue, rule, triggers).astype(float)
            chance = self.W @ y + self.B @ (self.XF @ y[self.fit])
            chance = np.where(self.status == "no control time", own, chance)
            general = np.where(self.status == "no control time", own, self.general(cue, rule, triggers))
            out[rule] = own, chance, np.where(np.isnan(general), chance, general)
        return out


def sign_flip_interval(difference, episodes, alpha=0.05, draws=200000, seed=2026):
    d, e = np.asarray(difference, float), np.asarray(episodes, float)
    n = len(d)
    if n <= 17:
        flip = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).astype(bool)
    else:
        flip = np.vstack([np.zeros((1, n), bool), np.random.default_rng(seed).random((draws, n)) < 0.5])
    u, v = flip @ d, flip @ e
    r, fixed = np.sort(u[v > 0] / v[v > 0]), int((v <= 0).sum())
    k = int(np.ceil(alpha / 2 * len(flip))) - fixed
    p = 2 * min(fixed + (r <= 1e-12).sum(), fixed + (r >= -1e-12).sum()) / len(flip)
    return (r[k - 1], r[-k], min(1.0, p)) if k >= 1 else (-np.inf, np.inf, min(1.0, p))


def summarise(reference, cue):
    names, who = np.unique(reference.rec.participant[reference.rec.onsets], return_inverse=True)
    episodes, rows = np.bincount(who).astype(float), []
    for rule, (own, matched, general) in reference.score(cue).items():
        low, high, p = sign_flip_interval(np.bincount(who, weights=own - matched), episodes)
        rows.append({"rule": rule, "description": RULES[rule], "participants": len(names), "episodes": len(own), "credited_%": 100 * own.mean(), "matched_%": 100 * matched.mean(), "matched_share_%": 100 * matched.sum() / max(own.sum(), 1), "general_cueing_points": 100 * general.mean(), "situation_points": 100 * (matched - general).mean(), "approach_points": 100 * (own - matched).mean(), "ci_low": 100 * low, "ci_high": 100 * high, "p": p, "episodes_without_control_time": int((reference.status == "no control time").sum())})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description="Share of FoG episodes credited to a cue sequence and its three parts: general cueing (any moment without FoG of the same participant), situation (added at matched moments) and approach of the episode (above matched moments). Input: CSV with one row per consecutive 0.5 s window and columns participant, segment, fog (0/1), one or more cue columns (0/1) and, if available, element (part of the protocol) and activity.")
    a.add_argument("windows")
    a.add_argument("--cue", nargs="+", default=["cue"])
    a.add_argument("--out", default="chance_share.csv")
    a = a.parse_args()
    T = pd.read_csv(a.windows)
    reference = ChanceReference(T["participant"], T["segment"], T["fog"], T.get("element"), T.get("activity"))
    R = pd.concat([summarise(reference, T[c]).assign(cue=c) for c in a.cue], ignore_index=True)
    R.to_csv(a.out, index=False)
    print(R.drop(columns="description").round(3).to_string(index=False))
