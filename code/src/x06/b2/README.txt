NCHU_5090_A01-X06-B2. One-time inference, counts only. Code-only ZIP.

Install src/x06/b2/ and run start_b2.sh in the locked WSL2 GPU environment.
No dependency installation or CPU fallback. Same execution lock as A2/B1.
Preflight validates Addendum C, all 85 G2C locks, 77 X06_STAGE entries,
14 T04 entries, locked model, T04 source, T03 algorithm, B1 source,
upstream archive and extracted Python source, A2-HF2 and adapter, env.
The T04 grid is parsed with exactly the nine authorized usecols. The full
frozen T04 grid has 35659 paired windows, 23 subjects, 459 sessions.
Because T04 serialized UTC as %.12g, recover exact times by projecting
only seven timing/identity fields from hash-verified T04 checkpoint
primary rows. Outcome values in checkpoint JSON are not decoded. The
checkpoint manifests must agree with the frozen source registry hash.
If checkpoints or required hashes do not match, STOP RC41 before raw.
No raw Event.csv or Polar ECG is needed or opened. T04's Polar shift
constant is verified but never applied to a Polar stream.

T04 read_stream and onto_session_grid are imported unchanged. Only four
registered PPG/ACC files per subject are allowed, each opened once.
The original unfiltered 25 Hz T04 UTC grid, polarity and native units
are preserved. The T04 filtered grid is used only to reproduce readiness.
Native E4 BVP/ACC=64/32 Hz; GW5 PPG/ACC=25/25 Hz. To meet the frozen
adapter input shapes, use fixed scipy resample_poly 25->64/32 separately
within finite aligned runs. This is a technical bridge not defined in the
DaLiA adapter, which accepts 64/32 Hz input. It does not recover lost
high-frequency content. No parameter fitting or target-based selection.
Use adapter.arrays unchanged for complete finite sessions. For gaps,
apply the exact upstream preprocessing functions within each contiguous
finite block, pool normalization over the available session features,
and use adapter.context. A missing 20 s context is NOT_AVAILABLE except
for OPS-10 at the actual session beginning. No gap filling or re-padding
at a gap. A missing observation advances the same prior by one transition
using a neutral uniform likelihood; the three output fields remain NA.
The network runs only for eligible windows, once per session/device;
independent upstream entropy/std decoders receive the same full sequence
and frozen transition matrix, as in B1. No reset within a session.
The T04 complete-window span defines the time grid, and usable support
comes only from PPG/ACC; no ECG or event reread to infer duration.
Presence fractions must match the T04 grid; mismatch stops.

Before enabling any real raw opens, run a full synthetic test using both
native readers, two sessions, a deliberate gap, timestamp round-trip,
exact nine-column projection, locked GPU decoder, paired counts, audit
and temporary output/manifest publication. Sandbox uses actual T04 and
adapter preprocessing with a surrogate decoder because TF/GPU/model
are not available. Sandbox also checks all real frozen grid keys by
usecols projection, hash verified. TEST_OUTPUT.txt contains actual results.
No real raw signals or outcome values in this ZIP.

On the PC the persistent log logs/X06_B2_FILE_OPEN_AUDIT_*.txt records
attempted raw opens before reading; a successful run requires all 92
unique allowed files and no others. The final audit is copied to
outputs/X06_STAGE/inference/FILE_OPEN_AUDIT.txt. Prior failed attempts
are referenced in later audit logs. No automatic retry. If any output
exists, STOP; do not remove it or rerun. On a failure before publication,
preserve the audit log for Director review before a technical retry.

Output inference/galaxy_belief.csv uses T04 device labels e4/galaxy (GW5).
subject,device,session,window_i,HR_BELIEF,ENTROPY,STD. A missing prediction
is encoded NOT_AVAILABLE in all three fields. 77 old hashes unchanged;
add output CSV and audit, giving 79 entries. No changes to frozen files
other than the explicitly authorized extension of X06_STAGE/SHA256SUMS.txt.
Count a subject if at least half of ALL paired T04 keys have finite HR
on both devices (no ECG denominator). RC42 if fewer than 18 of 23 pass,
with outputs preserved. RC41 preflight/synthetic failure; RC1 runtime
failure; RC0 success. Report only counts, hashes and integrity metadata.
