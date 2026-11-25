# MEGA-PNA 4-epoch pipeline test (seed 0, 24 Nov 2026)

Pipeline check only, **not a reported result**. Settings: batch 4096, accumulation 8,
512 iters/epoch, eval every 2 epochs. Full log: `logs/mega_pna_pipeline_test_4_epochs_seed0.log`.

| Epoch | Train loss | Val F1 | Val PR-AUC | Test F1 | Test PR-AUC | Test AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.168 | 0.00 | 0.020 | 0.00 | 0.037 | 0.94 |
| 3 | 0.016 | 0.19 | 0.332 | 0.32 | 0.469 | 0.99 |

Files: `config.yaml` (run config), `{train,val,test}/stats.json` (per-epoch metrics),
`logging.log` (repo log). Checkpoint not committed (`*.ckpt` is gitignored).
