# Engine Pulse — PS-09 Test Report

Team ByteClub · NASA C-MAPSS FD001

## Official FD001 test results

One prediction per test engine, at its final recorded cycle.
Lower is better for both metrics.

| Metric | Age-only baseline | Engine Pulse |
|---|---:|---:|
| RMSE (cycles) | 39.85 | 27.75 |
| NASA score | 26926.82 | 32704.18 |

## Early-warning simulation

A separate model was evaluated on 20 complete engine histories held
out from training for this simulation. The alert threshold was
20 predicted cycles remaining.

- Failures flagged at least 5 cycles early: 20/20
  (100.0%)
- First alerts with more than 20 actual cycles left:
  7/20. These are also included in the early-alert count.

## CPU prediction time

- Batch size: 100 engines
- Median over 10 runs: 1.95 ms
- Slowest run: 2.84 ms
- Timing measures prediction after input preparation.

## Simulated sensor stress test

About 10% of sensor values were removed, with spikes added to about
1% of the remaining readings.

- Clean test RMSE: 27.75 cycles
- Missing and noisy test RMSE: 28.29 cycles
- RMSE change: +0.54 cycles
