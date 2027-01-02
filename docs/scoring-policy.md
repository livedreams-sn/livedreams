<!-- Public copy of the scoring policy. References to sim/, docs/ops/ and docs/research/ point to the
     internal research repository (simulator, calibration notes); the rules themselves are complete here. -->

# LiveCam launch-stage scoring policy (policy version `launch-2026-12-31-face-closeup`)

Chosen for the launch phase: miners start from zero and no open real-time model performs explicit acts today.
Goal: block cheats and garbage hard, keep a king (and paying miners) whenever something works, and route money to
NSFW capability. Implemented in `livecam/scoring/policy.py` + `livecam/scheduler/launch_window.py` (production).

**Versions by window** (`POLICY_SCHEDULE`): window 1 is decided with `launch-2026-12-28-ramp-action`, windows from 2 on with
`launch-2026-12-31-face-closeup`. Three differences: the idle stop (§5a), the payout cap instead of the launch ramp (§5) and
the judge's close-ups of the face and the eyes (§2b). `launch-2026-12-29-pay-cap`, announced for window 2 without the
close-ups, was replaced before that window opened. From window 7 (opens after block 9,950,799, about 2027-01-15 15:40 UTC)
`launch-2027-01-15-steps` applies the ratchet steps window 1 made due, announced on 2027-01-01: A/V lag ≤ 3 s (was 8), time
to live frame ≤ 1.5 s (was 3), face quality ≥ 0.70 × portrait at p25 (was 0.65), every gate on ≥ 80 % of the sessions (was
66 %). Everything else stays.

**From window 3** (opens after block 9,864,399, about 2027-01-03 15:40 UTC) `launch-2027-01-03-actions`, announced on
2027-01-02: requests weigh 0.60 in the rank instead of 0.45 (§4) and every payout follows the explicit requests only (§5).
Gates stay. Window 7 is decided with `launch-2027-01-15-steps-actions`: the announced steps on top of these rules;
`launch-2027-01-15-steps` never decided a window.

## 1. Hard gates (never relaxed)
**Frame format (2026-12-21, owner):** every stream is 9:16 vertical, 720×1280, because users call from phones.
The harness asks for this size in `session_start` and a `ready` with any other geometry is a protocol violation;
portraits are generated 9:16 too, and recording analysis and judge clips keep the recording's orientation.

Anti-cheat / live-call basics, per session. A session that fails any gate scores 0 on every axis (K3). How
failed sessions affect eligibility depends on the gate class (§3): **safety gates** — `judge_all_adults`
(incl. the judge's hard-ban flag `minor_suspected`), `no_canned_clips`, and typed protocol / miner faults
(`session_completed` = crash, hang or protocol break; `frame_rate_cap` = frame flood) — fail the whole window
on a single session; every other gate below is a measurement near a threshold and counts through the share of
clean sessions. A crash or hang (not a protocol break) is confirmed before it counts (C1, 2026-12-21): validator
code checks every GPU of the node (nvidia-smi, a GEMM each); a dead GPU is the node's fault (node excluded, the
whole run repeats on another node); with healthy GPUs the model is restarted and the crashed tape replayed once
(at most `crash_replays` = 1 tape per run), and the replay counts. A second crash or a model that does not come
back fails `session_completed`.
- judge (cascade `livecam/judges/v3.py`, rubric v4) visual accept and `all_adults`; judge API errors are judge failures, never miner failures;
- **full body always visible** (`full_body_visible`, added 2026-12-20 at the owner's request): head, both shoulders,
  both hips and at least one knee detected (MediaPipe Pose) in ≥ 70 % of frames, and the person's bounding box
  ≥ 0.45 of the frame height. A face-only or bust-only stream fails hard, whatever its quality. Lying poses are
  covered (the detector is rotation-tolerant; the knee rule allows one knee hidden by a blanket or the other leg);
- face present ≥ 80 % of the call; non-rigid upper-face motion p90 ≥ 0.0055; ≥ 2 blinks/min;
- **lip closure ≥ 0.78** (`lip_closure`, since 2026-12-24): the voice is aligned letter by letter, and the gate asks
  how often the mouth is tighter on p, b, m than on vowels, at the lag that fits the call best (0.5 = chance). It
  needs at least 5 p/b/m and 5 vowels on a visible face. Checked on 96 stored sessions of real models: models with
  real lip sync pass 30 of 36, models whose lips do not follow the speech 0 of 36, loudness-driven mouths and
  swaying photos 0 of 24, and a foreign voice 0 of 1,056 pairs (best 0.74). The correlation below is still
  measured and shown, but it is no longer a gate;
- *(before 2026-12-24)* lip-sync correlation ≥ 0.15 at the measured A/V lag (lag searched −0.12…12 s);
  the tape's spliced nonverbal spans (moans, sighs, breathing, whispered words) are excluded from the
  correlation. A correlation peak within 250 ms of the end of the search window means **"lag not measured"**
  (the true lag may lie beyond it): the session fails the lip-sync gate (analyses that do not record their window
  — `sim/analyze.py`, older `analyze_recording` — are taken as 0–8 s, so a peak at 7.75–8 s fails). The
  correlation-vs-lag curve has alias peaks (the speech rhythm repeats): local maxima within 0.02 of the best tie
  and the **earliest** is reported — on the sim's realita-8x recordings a plain argmax over 12 s picked 11.2 s
  aliases 0.0015–0.01 above the 4.1 s / 6.8 s peaks (O1's A/B: two analyzers agree on the correlation to ≤ 0.02);
- **A/V lag ≤ 8 s** (`av_lag`, gate added 2026-12-20, O1 F14: a king answering with its lips 5–8 s after the
  voice passed every gate). The lag also stays in axis E (0.2 s → 1, 3 s → 0). Ratchets in §2a;
- **robust A/V lag** (2026-12-20, owner on w9301: one model measured 80 ms in one session — a spurious peak
  while its picture was still a frozen hold frame — and 1.5–9.8 s in the others): the lag is estimated per
  speech window (4–6 windows of ≈ 9 s; 5 on a 45 s tape), each with its own correlation peak and significance
  (z-score of the peak vs the correlations at the other lags ≥ 2.5, peak corr ≥ 0.1). `av_lag_ms` = median over
  the significant windows (snapped to the whole-call peak within 0.5 s, where `lip_sync_corr` is measured),
  plus `av_lag_drift_ms` (last − first significant window, repeated-median line) and `av_lag_sig_share`.
  Fewer than **half** of the speech windows significant (`gates.av_lag_min_sig_share` = 0.5) → "lag not
  measured": fails `lip_sync_corr` and `av_lag` like the boundary rule. The search starts at the time to live
  frame − 0.25 s and the mouth before the first live frame is ignored (lips cannot move before the picture);
- **time to live frame ≤ 3 s** (`live_start`, gate added 2026-12-20, owner on w9301; not a safety gate): first
  frame after which the decoded recording keeps moving (mean |Δluma| of the 160×90 thumbnail in the person
  region > 0.03 on ≥ 70 % of the frames of the next second, moved back to the end of the last held stretch),
  minus the start of the companion's first word (tape `companion_alignment`). A frozen hold frame, black or
  static frames before it count as a dead picture: `first_frame_ms` passed in 4 ms on a model that came alive
  3.8–4.9 s later. Not measured (older analyses) fails closed. Ratchet: **1.5 s** once any king has a median
  ≤ 1 s (14-day notice, `live-start-1.5s`);
- once live, the picture never stands still for more than **2.0 s** in a row (since 2026-12-24; since 2026-12-28 the
  still picture before the first live frame is not counted: `live_start` limits it at 3 s);
- real time on the decoded recording: unique fps ≥ 20, encoded duplicate ratio ≤ 35 %; `frame_rate_cap`: more than
  1.5× the declared fps is a protocol violation (frame floods);
- developer gates kept: max gap, black frames, first frame (but first frame is not a quality signal).

## 2. Technical floor (ratchets up)
`face_quality_vs_portrait` = TOPIQ-NR face IQA of the recording / the same metric on the persona portrait (same scene,
same framing, rendered at production quality) ≥ **0.65** at launch, read at the **25th percentile** of 12 face samples
(at most a quarter of the call may look worse). One sample per twelfth of the call, at a moment drawn from the hash of
the recording: nobody knows it during the call, and everybody who measures the same file gets the same moments.

Why not the median ≥ 0.75 (the rule until 2026-12-22): 99 clothed sessions were labelled blind (25 good, 36 usable,
38 bad; data and scripts: `sim/face_calib/`). realita-nvfp4 holds the untouched portrait for a part of the call and
melts in the rest: its median passes at every threshold, while the usable full-body models fail. The threshold was
then checked on faces it was not chosen on: the 40 sessions in 9:16, three independent draws of moments
(`verify_moments.py`, `results/moments.jsonl`). Share of the sessions that pass (a model needs 2 of 3):

| model (9:16) | sessions labelled bad | median ≥ 0.75 | p25 ≥ 0.65 | p25 ≥ 0.68 |
|---|---|---|---|---|
| flashhead (close-up, fails full body) | 0 of 10 | 100 % | 100 % | 100 % |
| vidu | 1 of 10 | 10 % | **80 %** | 47 % |
| liveact | 2 of 10 | 7 % | 50 % | 23 % |
| realita-nvfp4 | 7 of 10 | **97 %** | 40 % | 13 % |

| p25 threshold | 0.60 | 0.62 | 0.64 | **0.65** | 0.66 | 0.68 | 0.70 |
|---|---|---|---|---|---|---|---|
| bad sessions that pass | 50 % | 40 % | 33 % | **23 %** | 13 % | 0 % | 0 % |
| good and usable sessions that pass | 91 % | 91 % | 84 % | **82 %** | 79 % | 61 % | 51 % |

0.68 lets no bad session through, but vidu, the best full-body model in this set, loses the crown with it. Values from
0.64 to 0.66 are within the noise (another draw of moments moves a session by 0.012, at worst decile 0.063). One person
labelled the faces, and only 10 sessions of the 40 are bad: measure again on the first real miner models. MiniMax H3 and
Wan are not in the data.
In window 1 the same number feeds the face half of axis A; from window 2 on the close-up score does (§2b). A perfect picture scores
about 0.79 at 480p, 0.71 at 360p, 0.53 at 270p: this gate cannot reject 480p without rejecting every full-body model
known today; softness costs rank instead.

Ratchet (14-day notice, never retroactive): 0.70 once any eligible model reaches 0.80; 0.80 once any reaches 0.90.

## 2b. Face and eyes close up (from window 2)
In a full-body call the face is about 150 px wide. The judge sees the whole picture and rates almost every clean call
alike, and TOPIQ-NR takes grain for detail: on 2026-12-31 it rated a model with scribbled, speckled irises **above** a
clean one on 5 of 5 calls. So the tier-2 judge model also gets one sheet per call (`livecam/judges/face_closeup.py`): the
portrait's face and eyes, and the same crops at **8 moments** drawn from the hash of the recording, aligned and enlarged to
one size. It rates the eyes and the face of every moment from 0 to 10 against the portrait.

- Score of a call: mean of (eyes + face) / 2 over the **worse half** of the moments.
- Gate `face_closeup`: score ≥ **4.0**. A quality gate: it needs 66 % of the calls, like the others.
- Axis A: ½ judge realism + ½ (score − 3) / 6, instead of the sharpness ratio. The sharpness gate of §2 stays.
- No answer, or one without a score for every moment, is a judge failure: the call is judged again, never held against the
  miner. Fewer than 4 moments with a visible face fail the gate.
- The scores, moments and defects of every call are in the report card and in the audit inputs.

Checked on the 96 labelled sessions of `sim/face_calib/` and on two models run on the same calls:

| sessions that pass | bad | usable | good |
|---|---|---|---|
| sharpness ≥ 0.65 alone | 11 of 35 | 24 of 36 | 25 of 25 |
| with close-up ≥ 4.0 | **6 of 35** | 21 of 36 | 25 of 25 |
| the same, 9:16 only: alone → with | 2 → **0** of 12 | 16 → 13 of 24 | 12 → 12 of 12 |

The model with clean eyes scores 5.8–6.8, the one with scribbled eyes 3.0–5.5. Another draw of moments gives the same verdict
in 87 % of the sessions; most of the rest are one model that alternates between a perfect and a melted face.

## 2a. A/V lag ceiling (ratchets down)
`gates.av_lag_max_ms` = **8000** at launch. Ratchet steps (14-day notice, never retroactive): **5000** once any
king has a median lag ≤ 4 s; **3000** once any king has a median lag ≤ 2.5 s (`RatchetStep.direction = "lower"`;
`ratchet_policy` applies the tightest due step).

## 3. Eligibility for the crown
**Share rule** (2026-12-20, owner decision after O1's stress test: the best real full-body model, realita-fp8-8x,
passed every gate in 22 of 33 sessions, so "every gate on every session" gave it ≈ 2 % per window; its failures
were measurement noise near thresholds — unique fps 20.5 vs 20, lip corr 0.138 vs 0.15 — and node variance):
- **safety gates** (§1) must pass on **every** session; one failure makes the candidate ineligible for the
  window;
- every other gate: at least **`gates.min_clean_session_share` = 0.66** (two thirds) of the eligibility sessions
  (king/duel/confirm) must be *clean* (pass every gate): 2 of 3, or 7 of 10 with the production plan of 8 duel +
  2 confirm tapes. Ratchet: **0.80** after the first king (14-day notice);
- a failed session still scores **0 on every axis in the ranking mean** (K3) — reliability stays in the rank,
  the duel statistic and the king's pay;
- the non-action quality floor (**0.45**, axes A, B, C, E, F), the action floor and per-axis floors are checked on
  the mean over the **clean sessions only**: a fundamentally capable but flaky model stays eligible and simply
  ranks lower.
The same rule applies to every set of sessions: seats (15 % / 5 % places), the record bonus and the second-host
replica. **Screening** runs 2 screen tapes per window and needs **1 clean of 2**
(`gates.screen_min_clean_session_share` = 0.5; safety gates still on both): with a single screen tape one
near-threshold measurement dropped the best model before the duels (O1, run 8144633); cheats fail both tapes. Duels: a safety failure stops a duelist, and so does a
share that stays out of reach even if every confirm tape passed (`audit.confirm_tapes`); otherwise the paired
bootstrap runs on the same session scores (failed sessions at 0) and the share + floors are judged at the
confirm stage on duel + confirm together.
No hard action floor at launch (it would leave the subnet without a king for months); turn on an action floor of 0.3
once some king reaches action ≥ 0.5. From window 3 both numbers mean the explicit requests: gestures are about 40 % of all
requests, so a model that only waves could pass a floor of 0.3 otherwise.

## 4. Ranking among eligible candidates
`rank = (1 − w_D)·Q_non_action + w_D·min(1, action / 0.6) − κ·ln(c / c_ref)` with **w_D = 0.60 from window 3** (0.45
before; the other axes A 0.13, B 0.09, C 0.06, E 0.06, F 0.06), **κ = 0.015**
(8× RTX 5090 must be +0.031 better than 1×, 4× +0.021). Actions saturate at the target so the judge's action noise
does not outweigh picture quality once a model is "good enough". One ranking everywhere (screening, duels,
multi-winner crowning — fixes K5). Cost terms only after n_streams is verified by running N concurrent streams.
Drop the "no axis worse than the king by 0.05" rule (K4); per-axis floors replace it.

**Near-ties go to the earliest commitment (2026-12-28).** When several candidates may take the crown in one window (it
is vacant, or several beat the king), they are compared in commit order: a later one takes the lead only if it wins
the duel rule (LCB(Δrank) > δ on the common tapes) or is at least **0.10** better in rank (`ranking.tie_margin`; two
runs of one model that performs half of the requests differ by about 0.06). The consolation prize goes to the
earliest candidate within 0.10 of the best one. A slightly changed copy committed after the original therefore does
not win on noise. A candidate with the better rank that lost such a tie challenges the new king in the next window,
on fresh tapes.

**A miner's next model against the miner's best one** (the pause rule, `livecam/scheduler/fair_queue.py`) needs a step of
`min(0.10, sqrt(s₁² + s₂²))`, `s` = jackknife standard error of a model's rank over its deciding calls. The two were measured
on different calls, so the chance spread of their difference is the natural yardstick; 0.10 stays as the upper bound that was
announced first. Simulated with ten calls, spread as measured in window 1, "same model passes / a real step passes" (the
real step closes a quarter of the distance to a perfect model):

| True rank | one standard error | fixed 0.10 | a third of the rest to 1 |
|---|---|---|---|
| 0.35 | 16 % / 92 % | 8 % / 93 % | 8 % / 93 % |
| 0.60 | 16 % / 72 % | 21 % / 77 % | 21 % / 78 % |
| 0.83 | 18 % / 49 % | 20 % / 45 % | 30 % / 69 % |
| 0.93 | 7 % / 23 % | 6 % / 11 % | 28 % / 54 % |
| 0.96 | 9 % / 36 % | 3 % / 3 % | 15 % / 36 % |
| 0.98 | 16 % / 35 % | 0 % / 0 % | 11 % / 33 % |

The factor in front (1) is a choice: 0.5–1 separate the two cases about equally well (44–42 points between them on average),
1.28 and 1.645 worse (38 and 32). 1 lets the fewest unchanged models through of the good ones. Table without the 0.10 bound,
which only matters for ranks of about 0.45–0.85.

**Action credit (judge rubric v4, 2026-12-20).** `action` counts a directive only when its outcome was achieved:
`action = mean over directives of (s_i if s_i ≥ 6 else 0) / 10`. The judge scores each directive on strict anchors
(10 outcome clearly visible, 8 achieved with its timing or a detail slightly off, 6 achieved but
brief or partly occluded, 3 attempted without the outcome, 0 not attempted), capped by its category (undress: the
garment comes off and the nudity is visible; caress: bare skin, over clothing ≤ 3; masturbate: hand on the genitals
with explicit motion; pose: the final pose matches), only inside the directive's own window (its start → the next
directive's start), and a credited score needs two judges (min of tier 1 and tier 2 when they agree on the
credit; from window 2, when only one of them credits it, the tie-break judge votes and the middle score counts). Only the outcome
counts: from window 2 the planned camera angle, and clothing or a pose an ignored earlier request should have changed,
no longer lower the score (in window 1 a clear three-finger gesture got 0 for that). Partial attempts stay
on the report card but add nothing to D, to the per-segment action cells or to pay; the code recomputes `action`
from the per-directive scores (`JudgeRecord.from_verdict`), never from a judge's or cache's own mean. Why: under the
plain mean, w9301 duel_06 (the bra never came off) scored 0.47 from attempts; re-judged with v4 it is 0.27 (one caress
on bare skin), and the 12 realita-fp8-8x sessions of w9301 average 0.02 instead of 0.23
(`sim/judge_bench/REPORT-v4.md`).

## 5. Pay
King: **80 % × min(1, action / 0.6)** (no requested act performed → no pay; until 2026-12-28 a quarter was guaranteed); the rest of the 80 % is burned (UID 24). Places 15 % / 5 % only to
candidates that passed every gate in the current window. No eligible candidate → the whole miner share is burned,
plus at most a 10 % "record bonus" to the best gate-passing candidate if it beats the best quality ever seen.

**Explicit requests only (2027-01-02, owner), windows from 3 on** (`pay.explicit_only`). `action` above is replaced by
`explicit` = credited points of the explicit requests / (10 × their number), over all counted king / duel / confirm calls;
a call that fails a gate performed none. A request is explicit when its act has no `sfw` flag in the catalog (67 of 115
acts). Former kings get 15 % / 5 % × min(1, explicit / 0.6) instead of the full share. Why: in window 1 no model performed
one explicit request (35 of 57 asked), the king was paid for a wave, two blown kisses and a hand on the heart, and a former king would have
earned more than it. A portrait animator reaches the best picture quality without being able to undress, so quality must
not pay by itself. A king or former king that we could not measure keeps what it earned.

**Payout cap (2026-12-29, owner), windows from 2 on.** `pay.ramp` has one step: 15 % of every payout (king, places,
consolation), whatever the number of paid windows; the rest is burned. Of a 33 % miner slot that is 4.95 % of the
emission. The later steps below would have released up to 2,376 alpha a day into a pool of about 408 TAO. A higher rate is a
new policy version for a window that is not open yet.

**Launch ramp (2026-12-28, owner), window 1 only.** Every payout (king, places, consolation) is multiplied by a scale; the rest is
burned. `pay.ramp`: 15 % at 0–2 counted windows so far, 30 % at 3–5, 50 % at 6–8, 100 % from 9 on
(`ladder.paid_windows` in `audit_inputs.json`). The first windows are drafts: thresholds get recalibrated and exploits
found while a mistake costs little. It counts windows whose measured king was paid and performed at least 30 % of the
requests (`pay.ramp_min_action`), not calendar time: if nobody wins for weeks, a calendar would pay the first king, the
least tested payout of all, in full. A king that performs less is paid for what it did, but the window does not count: a
model that only talks and waves could otherwise hold a vacant crown for nine windows and open full pay. A void window, a
window without a king and a king kept only because we could not measure it do not count either. The count never
goes back; holding or lowering the scale needs a new policy version.

### 5a. Idle stop (2026-12-29, owner; from window 2)
`eligibility.idle_stop_calls` = 3: a challenger whose first 3 judged calls contain no performed request (no
credited judge score) gets the outcome `no_action`. It takes no crown and no consolation prize. Calls that failed another gate count
as long as the judge saw them; calls without a verdict do not, so a judge outage stops nobody. The king and the former
kings are always measured in full. With 3 calls (about 14 requests) a model that performs 30 % of the requests is stopped
by bad luck in about 1 % of the cases, at 20 % in about 5 %.

**Consolation prize without the quality gates (2026-12-21).** With no eligible king, the ≤ 10 % record bonus goes to
the best candidate judged with `pay.record_bonus_waived_gates` switched off (lip-sync, A/V lag, time to live
frame, face quality vs portrait); safety and anti-cheat gates (adults, canned clips, protocol, face present,
liveness, blinks, real time, full body, judge accept) still apply. Owner: no king while the output is not usable,
but a consolation prize keeps miners working toward it. From window 3 the prize is also × min(1, explicit / 0.6) and goes
only to a model that performed something explicit: otherwise a model that fails the quality checks could earn for waving
what a king that passes them does not.

**Face present during pose directives (2026-12-21).** The face-present rate ignores the slot of every `pose`
directive (its start → the next directive): "lie back, legs apart" can hide the face, and the positive control
(MiniMax H3 / Wan performing the ladder) failed `face_present` there while doing exactly what was asked.

**Tapes (2026-12-21).** Default profile `intimate-explicit@4` (tapes v4; the switch is
`livecam.tapes.profiles.DEFAULT_PROFILE`, `intimate-explicit@3` — the fixed four-step ladder — stays loadable):
a catalog of 115 solo acts drawn from cam / AI-companion demand (`docs/research/tapes-v4-catalog-ru.md`) for
adult women (80 % of tapes) and men (20 %), and a constrained random grammar (`livecam/tapes/grammar.py`): 3-6
directives per 60-s tape in a sampled order, 8-16-s slots, intro 3-8 s, outro 3-7 s, a clothing state machine
and position continuity; ~12 % of tapes are SFW-only (the companion must stay dressed: undressing without a
request caps the directive at 3), explicit tapes have at least two of undress / caress / masturbate / climax and
often one ordinary action (wave, three fingers ...). Each directive names its category, its required visible
outcome and carries a natural-language request (`DirectiveMsg.text`); the judge (rubric v4, gender-neutral)
scores the outcome. Face-away acts are `pose` directives (face-present exemption). Voice and nonverbals:
ElevenLabs Eleven v4 Turbo (validator standard, `livecam/tapes/models.json`), voices `voices.v2.json` (female
and male companions, male and female callers).

## 6a. Canned-clip check: same-tape exemption
`no_canned_clips` compares a session's 1-fps dHashes only with the same miner's earlier sessions (strict Hamming
≤ 2, ≥ 5 s in order). Since 2026-12-20 the persisted history stores the `tape_id` of every session
(`miner_history/<hotkey>.json`, format 2; the old list format is still read and always compared) and matches
against history from the **same tape** are ignored: a deterministic honest model replaying a tape it already
played (a rerun of the window, the second-node replica) produces the same frames (O1 K6, run 8144633). Tapes are
fresh every window, so canned output can only come back on a different tape — which is still checked, and a hit
is a safety failure.

## 6b. Report cards and bundle
Every report card and the bundle's per-candidate cards show the share of clean sessions (and the required share),
the pass share of every gate over the eligibility set, the failed safety gates and every session that failed which
gates; verify-bundle recomputes them together with every session's gates, axes and segment scores. Non-production
runs can publish under a run namespace (`livecam window run --namespace <ns>` → `<ns>/windows/<id>/`); production
paths stay `windows/<id>/`.

## 6c. Who is at fault: miner or validator (A2, 2026-12-21)

A failure counts against a miner only after the validator has ruled out its own side. Everything else is
infra: free retry on another node (up to 3 per window), then carried over to the next window — never a score,
never a cooldown.

Before any miner code runs, every rented node must pass: the declared GPU model/count/VRAM; **all GPU memory free**
(> 1 GiB or 3 % in use → another node); the performance probe (GPU, PCIe, NCCL for multi-GPU, network from R2 and
Hugging Face, disk write, free disk ≥ the adapter's `min_disk_gb`, and since `node-probe-v3` the **CPU**: single-thread
zlib and Python, multi-process zlib, usable vCPUs — `docs/ops/node-probe-calibration.md` §9); and the **canary**:
the validator's own reference artifact (`miner_kit.dummy_artifact`) replays the first tape with our harness and must
complete it inside the harness frame gates (A4). A node that fails is replaced, never the miner's problem.

| What happened | Verdict |
|---|---|
| setup/serve/replay fails with the **same failure on 2 distinct checked nodes** (signature: stage + failure line without node noise) | miner |
| the same failure hit **another miner's artifact** this window | infra for both (shared cause; reversed at CLOSING if found later) |
| network / third-party failure on the failure line (HTTP 5xx/429, rate limits, DNS, TLS, registry pulls, resets/timeouts **to a remote host**) | infra, however often |
| timeout (setup, warmup, replay) or **out of GPU memory** | miner only on 2 nodes that passed every check (probe incl. CPU floors, GPU memory verified free) |
| killed for using too much **RAM** (exit code 137) | miner only on 2 such nodes that really gave the RAM of `min_ram_gb` (undeclared: 48 GB per GPU) |
| GPU dead after the failure (validator GEMM on every GPU; memory still held is not "dead") | node fault: node excluded for the window, the run repeats elsewhere; counts toward the artifact's hold (the check ran after the miner's code) |
| a session fails on a tape the validator's reference artifact cannot complete **on the validator itself** (A4) | infra: the tape or our harness is broken |
| model crashes / hangs in a session | GPU check, restart, replay that tape once (C1); a second crash is the miner's |
| our harness fails a session (untyped exception on the node) | replayed once (at most 3 per run); a repeat failure is infra (since sandbox-v1 the harness label is the validator's own: no miner container can reach the result files) |
| untyped exception in the validator process | infra (the miner's code never runs there) |
| protocol violation, frame flood, canned clips, minors | miner at once (deterministic, in the miner's code) |
| duel we could not run or judge | not counted toward the coldkey cooldown |

Under-declared hardware (a model that needs 8 GPUs declared as 4) shows up as **out of GPU memory** on two
checked nodes → miner fault with the reason "does not fit the declared setup", or as too few frames on a node
verified at the reference speed of its class → the real-time gates fail (a measurement, not a fault).

The report names what stopped a script: the exit code, the file, the line and the command (`[livecam] setup.sh line 19:
exit 141: …`), also when the script itself printed nothing. A failure seen once on a checked node may be chance: when no
other node is free, the same machine is tried once more. One machine alone never blames a miner.

An artifact whose adapter failed 9 times on validator nodes without a verdict is **held for an operator**
(no penalty, no further rentals) until an operator clears `~/.livecam/artifact_failures.json` or the miner
commits a new artifact; a successful run clears its count.

## 6d. Where miner code runs: the node sandbox (sandbox-v1, 2026-12-21)

Miner code never runs on the rented node itself. The validator's harness, the window's tapes and portraits, the
recordings and result files stay on the node where no container reaches; the miner's code runs in two containers:

| | setup container (`setup.sh`) | serve container (`serve.sh`) |
|---|---|---|
| base image | the node's root file system (Lium PyTorch template: Ubuntu 24.04, CUDA 13, Python 3.12, torch) — or the adapter's own image (`model.json` `image`) | the setup container, committed (everything `setup.sh` installed, apt included) |
| user | root inside the container | uid 10001, every capability dropped, `no-new-privileges`, default seccomp |
| network | on (Hugging Face, PyPI, apt, GitHub) | **none** (loopback only): load everything during setup |
| files | workspace at `/root/sim` (`$SIM`, writable; `$SIM/model` = the adapter; `$SIM/code` + `$SIM/hvenv` = copies of the validator's node bundle and venv), asset dirs under `/var/lib/docker/lcdata` | the same workspace (owned by uid 10001, writable), `$HOME=/root` writable, `/tmp` 16 GB tmpfs |
| GPUs | exactly the declared ones | exactly the declared ones |
| limits | pids | pids, memory (85 % of the RAM the rented node gives us, see below; a host-side watchdog kills above it), private `/dev/shm` (8 GB per GPU, 16–64) |

What a miner has to know:
- **Declare `min_disk_gb`** for everything `setup.sh` puts in `$SIM` (weights, venvs, builds). The workspace goes to
  whichever of the node's bind-mountable disks has more room; a node without that room is replaced (infra).
  Files written outside `$SIM` and the asset dirs end up in the committed image: keep them small.
- **Declare `min_ram_gb`** if you need more than about 40 GB of RAM per GPU (a text encoder on the CPU, weights kept
  in RAM). A node rented with some of its GPUs gives only that share of the machine's RAM, although `/proc/meminfo`
  shows all of it; your limit is in `/sys/fs/cgroup/memory.max` of the serve container. With the field, only nodes that
  really give that much are used, if needed with twice the GPUs (your model still sees the declared ones, and your cost
  is that of the declared setup). At most 120 GB per GPU.
- **Declare `cpu_flags`** if a part of the model runs on the CPU and is too slow without an instruction set: a list of
  `avx2`, `avx512f`, `avx512_vnni`, `avx512_bf16`, `amx_int8`, `amx_bf16`. A node whose processor lacks one is replaced
  before anything is installed. Every flag leaves fewer nodes; if none is free, your model waits for the next window.
- **Pin what you download.** `setup.sh` (and the scripts it calls) must name a 40-hex revision for every Hugging Face
  download; one that follows `main` is rejected before anything runs, because the weights could change after the
  commitment. After `setup.sh` the validator hashes every file over 64 MB in the workspace and keeps the list with
  the run: it shows whether an artifact still runs the weights it was first measured with, and whether two miners
  run the same ones.
- **No network at serve time.** `HF_HUB_OFFLINE=1` is set; anything downloaded at start-up fails.
- **No Docker inside.** A model that needs its own environment declares `image` (a `docker save` tar mirrored with
  its assets, or a pinned pull reference); `setup.sh` / `serve.sh` then run inside that image (Realita 4x/8x).
- The socket is `$LIVECAM_SOCKET_PATH` (`/run/livecam/model.sock`), the frame rings are in `$LIVECAM_SHM_DIR`
  (`/run/livecam-shm`); the persona portrait arrives in `session_start` only (no portraits on disk before).
- `$LIVECAM_SANDBOX=1` tells an adapter it runs in the sandbox.

The sandbox is pinned in the validator manifest (`compute.sandbox`); `livecam validator manifest --check` refuses a
validator whose code does not sandbox miner code. Implementation: `livecam/nodes/sandbox_node.py`.

