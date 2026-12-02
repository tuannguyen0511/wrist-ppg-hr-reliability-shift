# CNN release assets (planned, not shipped)

SOURCE_SUPPORTED: seven final PyTorch CNN weights from source-only T03B, trained only on PPG-DaLiA; no GalaxyPPG or WESAD data were used. Sizes and SHA-256 recorded by the Director on 2026-12-02. NOT_VERIFIED: the actual weight bytes were not supplied. The files must remain outside the git tree; `*.pt` is ignored. Each is 34,075,318 bytes.

| Filename | Size (bytes) | SHA-256 |
|---|---:|---|
| `cnn_final_rep00_best.pt` | 34075318 | `99f41e26a86d8fa027e6bde438391e7a2c55e3cf6133febd06360b441a0cf352` |
| `cnn_final_rep01_best.pt` | 34075318 | `f57aa556bfdff2881c3858afeb5d2235e6f7f29386432fd1946e97ac99eed46d` |
| `cnn_final_rep02_best.pt` | 34075318 | `86992b380eef9fde1274f43ce4a153a0f564686ea8041070c2ec5f73cd1ec2e9` |
| `cnn_final_rep03_best.pt` | 34075318 | `8074685e8d9385deb44ac2de90c2be3d116aeb259c4915c642169b5512ce3fd7` |
| `cnn_final_rep04_best.pt` | 34075318 | `6a13d672b5d616e9836e5ea8c409cb6ff25e7b039f4fb4cee058bb0b7f8c282d` |
| `cnn_final_rep05_best.pt` | 34075318 | `b878209ce83bf6f36318af82260d1b384322b71905ef8704a14a7d0174deda5a` |
| `cnn_final_rep06_best.pt` | 34075318 | `aab0086abedbf789caf9b14830bab11c9dada8a26abd0b3d1618fbb2f3ae46d0` |

Attribution: Reiss, Indlekofer, Schmidt, Van Laerhoven, “Deep PPG: Large-Scale Heart Rate Estimation with Convolutional Neural Networks,” *Sensors* 19(14):3079, 2019, https://doi.org/10.3390/s19143079; PPG-DaLiA dataset https://doi.org/10.24432/C53890, CC BY 4.0 (recorded). These are trained models, not a copy of the dataset.

Security warning: `.pt` files are Python pickles. Loading untrusted pickles can execute code. Obtain them from a trusted source and verify byte size and SHA-256 before loading. A matching hash proves byte integrity, not safety.

## Attachment procedure (text only; PI approval required)

1. Copy the seven final weights from the approved local workspace to a separate asset directory; rename each to the exact name above. Verify every size and SHA-256 against this table.
2. After PI approval, use an existing remote GitHub repository and the approved tag `v1.0.0`. Do not create or push anything from this preparation task. Confirm the remote and authenticate interactively in the authorized session.
3. From the external asset directory, the planned command is:

```text
gh release create v1.0.0 --title "v1.0.0 - frozen code, aggregate results and CNN weights" cnn_final_rep00_best.pt cnn_final_rep01_best.pt cnn_final_rep02_best.pt cnn_final_rep03_best.pt cnn_final_rep04_best.pt cnn_final_rep05_best.pt cnn_final_rep06_best.pt --repo tuannguyen0511/wrist-ppg-hr-reliability-shift
```

4. Verify the seven uploaded asset names and sizes against the approved metadata. The release wrapper supports a dry-run asset hash check and a separately confirmed asset operation. No asset was attached or uploaded here.
