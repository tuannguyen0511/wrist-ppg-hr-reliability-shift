NCHU_5090_A01-X06-C0-DIAG | 2026-11-28
Authorized by the Director order, after C0 RC43 STOP. Run from Git Bash via WSL2.
Read-only diagnostic. No C0 bridge, training, score fitting, tau change, target inference,
HR_ECG parsing or model save. No new files under X06_STAGE, including manifest.
Existing C0 preflight is imported only after verifying its exact SHA-256
156c4f55c3754b05bc24547d799c810397b2e8747931785833c97fd5e684aed7.
Preflight hashes all 85 G2-C and 79 stage entries (including the two frozen target
prediction tables as opaque bytes ONLY), Amendment C1 and all 15 DaLiA pickles.
No WESAD/GalaxyPPG raw files or target table fields are accessed. No other model
than S2 raw and S2 inference is loaded. Existing locked code and environments
are not changed. Recheck stage and G2-C on exit; no writes to frozen files.
D1: compare all model weights layer-by-layer in raw and inference prefix, including
nontrainable weights. Check exact max diff zero. Refit upstream Gaussian prior in
RAM, using exactly adapter.load(path,n)[1] on the 12 recorded training subjects
in the recorded order. This requires DaLiA training pickle labels as explicitly
required for D1, not the T03 HR_ECG column. No other-subject network inference.
D2: inspect serialized loaded graph (both raw and prefix), report LSTM dropout
and training kwargs (empty list = no stored training kwarg).
D3: tf.keras.models.clone_model, change only LSTM dropout config to 0.0, copy all
weights by layer name; verify copied weights and preserved training flags. Both
clones remain in RAM and are never saved. Use identical S2 inputs; probabilities
and full HF2 continuous decoder use batch size 128, fresh prior per uncertainty.
D3 PASS iff all five differences <= 1e-4. D4: same locked prefix object, public
set_random_seed(20261126) immediately before each decode. D5: same locked object,
public seed resets 1..10 immediately before each decode, no internal RNG reset.
SD is SAMPLE SD (ddof=1) across the ten draws. Report median/P95/max across windows.
Range fractions use inclusive endpoints. D5 pass iff HR fraction >= .70.
DROPOUT_ONLY YES iff exact D1 (both maxdiff zero), D3 and D5 pass. D4 descriptive.
RC0 means diagnostic completed with integrity unchanged (YES or NO verdict).
RC41 means preflight or final integrity failure; RC1 means diagnostic runtime
failure. An incomplete diagnostic has NOT_EVALUATED verdict. No retry/tuning.
Results printed only to terminal and the outer execution log; no arrays saved.
Synthetic tests: 9 unittest cases, actual upstream prior fit math with a NumPy
constant shim; synthetic layer graph and weight tests; no real TF/GPU runtime
or S2 model available in sandbox. PC runtime is required for D1-D5.
