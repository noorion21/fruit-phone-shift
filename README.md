# KBTU daily cognitive activity study: per-second headset data

Processed data from the Neurable MW75 Neuro headset and app for the KBTU study participants. Exported 2026-10-27.

## Files

| File | Contents |
|---|---|
| `seconds_nNN.csv.gz` | One gzipped CSV per participant, where `NN` is the participant's row number (`N`) in the sheet KBTU sent us. One row per second of recording. |
| `summary.csv` | One row per participant: session count, second count, and first and last session start. |

The files include each participant's account email. Handle them as personal data.

## Participants

| N | Platform | Sessions | Seconds | Hours | First second (UTC) | Last second (UTC) | Seconds passing the quality cut |
|---|---|---|---|---|---|---|---|
| 1 | iPhone | 14 | 32,979 | 9.2 | 2025-10-01 22:43 | 2025-10-09 09:38 | 85% |
| 2 | Android | 5 | 24,588 | 6.8 | 2025-09-30 04:02 | 2025-10-03 07:54 | 73% |
| 3 | Android | 15 | 54,920 | 15.3 | 2025-10-01 04:17 | 2025-10-09 11:42 | 89% |
| 4 | Android | 16 | 101,797 | 28.3 | 2025-10-01 12:32 | 2025-10-09 10:47 | 82% |
| 5 | iPhone | 26 | 109,329 | 30.4 | 2026-01-17 11:31 | 2026-01-30 08:30 | 85% |
| 6 | iPhone | 26 | 119,599 | 33.2 | 2026-01-10 12:01 | 2026-01-30 08:46 | 84% |
| 7 | iPhone | 41 | 88,933 | 24.7 | 2026-01-10 12:19 | 2026-01-30 08:33 | 69% |
| 10 | iPhone | 35 | 123,996 | 34.4 | 2026-04-06 05:13 | 2026-04-17 11:05 | 83% |
| 11 | iPhone | 21 | 120,522 | 33.5 | 2026-04-06 05:09 | 2026-04-17 10:59 | 76% |
| 13 | Android | 15 | 121,027 | 33.6 | 2026-04-20 04:48 | 2026-05-02 06:51 | 73% |
| 14 | iPhone | 42 | 77,272 | 21.5 | 2026-04-20 07:34 | 2026-04-30 12:00 | 70% |
| 15 | Android | 14 | 78,272 | 21.7 | 2026-04-20 04:43 | 2026-05-02 08:59 | 87% |
| **Total** | | **270** | **1,053,234** | **292.6** | | | **80%** |

The export covers every session these accounts ever recorded. Trim to your study window using `occurred_at_utc`. The quality cut is described under Quality flags.

Rows 5, 6 and 7 each list two emails. In each row only one of the two has an account, and the data comes from that account. These three participants used the beta version of the MW75 Neuro app, which keeps its data separately from the store version. Their data has the same columns and format as everyone else's.

### Sheet rows with no data

| N | Why |
|---|---|
| 8, 9 | The account exists but never recorded a session. |
| 12 | No account was found for this email. |

`summary.csv` counts 15 sessions for N=1, 27 for N=5 and 38 for N=10. One session each for N=1 and N=5, and three for N=10, recorded no per-second data, so they don't appear in the files. That's also why `summary.csv` gives N=5 a first session of 2025-10-03 and N=10 one of 2026-01-30, even though their data starts on 2026-01-17 and 2026-04-06.

Deleted sessions and Neurable's internal test sessions are excluded. Nothing else is filtered: every second the headset recorded is included, whatever its quality.

## Sample rate and timestamps

- The headset reports one row per second (1 Hz).
- `occurred_at_utc` is UTC with no time-zone suffix. Kazakhstan local time is UTC+5.
- Missing seconds are not filled in. Within a session, 96.2% of consecutive rows are 1 s apart, 3.1% are 2 s apart, and the rest have longer gaps where the phone missed packets from the headset.
- Rows are ordered by participant, then time.

## Columns

| Column | Range | Meaning |
|---|---|---|
| `n` | 1–15 | The participant's row number in the sheet KBTU sent us. |
| `email` | | The account email from that sheet. |
| `session_id` | UUID | One recording session, from pressing start in the app to stopping. Group by this column to split sessions. |
| `occurred_at_utc` | | The second this row covers, in UTC. |
| `focus` | 0–1 | The headset's focus score. Higher means more focused. |
| `focus_pbad` | 0–1 | The probability that this second's signal is too poor to trust the focus score. See Quality flags. |
| `left_pbad`, `right_pbad` | 0–1 | The same probability for the left and right ear-cup channels on their own. |
| `left_delta` … `left_gamma` | 0–1 | Relative band power on the left ear-cup channel. See Frequency bands. |
| `right_delta` … `right_gamma` | 0–1 | The same for the right ear-cup channel. |

## Frequency bands

The headset computes each band's share of total EEG power on each side, so values are unitless fractions, not µV².

| Column suffix | Band |
|---|---|
| `_delta` | 2–4 Hz |
| `_theta` | 4–8 Hz |
| `_alpha` | 8–13 Hz |
| `_beta` | 13–30 Hz (all of beta) |
| `_low_beta` | 13–20 Hz |
| `_high_beta` | 20–30 Hz |
| `_gamma` | 30–45 Hz |

- `beta` covers the same range as `low_beta` plus `high_beta`. Don't add all seven columns together.
- The five main bands (delta, theta, alpha, beta, gamma) sum to about 1. In this data the per-participant median sum is 0.95–0.98.
- Between 1% and 8% of each participant's rows have every band at 0. These are seconds the headset couldn't measure. All of them have `left_pbad` of 0.5 or higher, so the quality cut below removes them.

## Quality flags

The three `pbad` columns estimate how likely it is that a second's signal is bad, for example from poor electrode contact, movement, or the headset being off. 0 is clean and 1 is certainly bad.

Neurable's own analyses keep a second only when `focus_pbad`, `left_pbad` and `right_pbad` are all below 0.5. That cut gives the "seconds passing the quality cut" percentages in the participants table. The files keep every second so you can choose your own threshold.
