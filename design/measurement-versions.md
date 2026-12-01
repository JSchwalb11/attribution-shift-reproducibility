# Clean measurement versions

The clean tracking–cost analysis uses the original successful acquisition
scores and their recorded costs. The final clean availability table and
revised target-class localization analysis use a later, corrected score ledger.
These are intentionally distinct panels.

| Clean evidence | Scheduled | Measured in the normalized domain |
|---|---:|---:|
| Original timed acquisition | 5,924,100 | 4,853,114 |
| Final score ledger (Table B.1) | 5,924,100 | 5,396,411 |

The increase of 543,297 observations comprises 543,295 revised localization
scores and two recovered MaxSensitivity scores.

## MaxSensitivity

In the original clean shards, 191,098 of 191,100 scheduled MaxSensitivity
observations are measured. The two remaining observations are recorded as
`execution_failure`, with no accepted numerical score. Both failures were
native-precision disagreements with an independent reconstruction.

The final clean score ledger records 191,098 unchanged measured observations
and the same two originally failed observations now measured with
`score_source=native_precision_max_sensitivity_replay`. The two keys match
the failed acquisition records. The elapsed times in the revised ledger
match those failed-attempt durations within 1.11e-16 seconds; they do not
provide independently timed successful evaluations. Consequently, final
score availability is 191,100/191,100, while the clean tracking–cost analysis
retains the original acquisition statuses and does not assign the failed
attempt durations to the recovered scores.

## Revised localization

The five final target-class localization metrics retain all 281,165
original measured endpoints (maximum absolute score difference 1.11e-16)
and recover 543,295 formerly unavailable scores, to 824,460 measured
endpoints. The recoveries comprise 543,270 records previously missing an
explained-class reference and 25 previously outside the registry domain.
[The localization reproducer](../clean-localization/) independently verifies
retention and counts reference availability at the image–checkpoint level,
then reports class and checkpoint coverage. No recovered timing is assumed.

## Provenance and checks

The version comparison used only the original clean numerical shards and
the final clean score ledger. Its audited source signature is
`617beb41b69747b1d7ecd853295ba1e44f42e2bb0ca19c1b2a3c7cdc0f9d383a`
(SHA-256, `clean-analysis-ready-42-r2-20261124/clean-scores.parquet`).
The original compact shard roster is `clean/manifest.csv`
(SHA-256 `0c9e7002ac6aca467c9653c0cae827e4610d7e075bd3506f2dccfbfadb956b69`).
The released [final availability table](../supporting/data/availability-by-criterion.csv)
records the final counts; its clean raw count (5,397,799) also includes
1,388 finite IROF scores outside the normalized domain. The two recovered
MaxSensitivity scores are documented here in aggregate; their original
failed rows remain in the timed clean input.
