# Reproduction contract

Reference numerical execution: CPython 3.8.5, NumPy 1.24.4, Windows x64. The setup script pins both download hashes. The fresh-run command checks the interpreter patch version, NumPy version and unmodified native summation before simulating. Results on other execution platforms are not claimed as validated here.

## Main experiment

The 12 scenarios MAMD01–MAMD12 use the original seeds `2026101481` through `2026101492`. Each controller executes 600 physical updates at 0.1 s, target 0.65 and gamma 0.25. All controllers in a scenario receive the same sensor innovation stream and external disturbance; closed-loop measured states can differ. The original ideal model rate is used.

IAE is `0.1 * sum(abs(post_step_state - 0.65))`. Final command TV uses the 599 successive normalized-command increments, without adding a startup jump. The final band count uses the last 100 states and tolerance 0.05. Paired effects are computed within a scenario before taking the median; a ratio of separate method medians is not substituted.

The saved-data checker independently uses `math.fsum` for metric recalculation with an absolute/relative tolerance of 1e-12. Table comparisons use the article's rounding: four decimal places in Table 5 and two decimal percentage places for reported paired effects and bootstrap limits. The complete fresh-run comparison separately requires exact canonical trace/metric hashes on the reference platform.

Table 4 A uses 10,000 paired bootstrap resamples with seed `2026101498`; Table 6 A uses seed `2026101499`. Sorted estimates at zero-based positions 250 and 9750 reproduce the original descriptive interval rule. Shared case indices are used across paired metrics/arms. The intervals are descriptive and do not prove universal superiority.

## Available suites

| Command suite | Fresh trajectories | Original datasets |
|---|---:|---|
| `main` | 36 | `tank_mamdani_reset_confirmation_20261015` |
| `reset-ablation` | 48 | `tank_play_reset_confirmation_20261014` plus `tank_play_reset_factorial_20261014` |
| `calibration` | 21 | 18 competitor runs plus 3 dynamic PFC references |
| `measured-reference` | 12 | Dynamic/stationary PFC, ideal/estimated rate |
| `all-available` | 117 | All of the above; no missing study is synthesized |

The original numerical functions are called with fresh controllers/plants. Stored raw trajectories are read only as comparison references after each new computation. New raw outputs, metrics, comparisons, environment metadata and the exact publication manifest used for the run are saved under a new `runs/reproduce_*` directory. A partial/failed run is preserved for inspection. Original references are never overwritten.

## Version sensitivity

The separate Python 3.12 sensitivity run is preserved under `evidence/python312_sensitivity/`. In MAMD02, at zero-based step 57, IT2's original correction was `-2.7755575615628914e-16`; Python 3.12 returned exactly zero. That changes the literal strict reset condition and the subsequent play state. Python documents the [change to floating-point sum in 3.12](https://docs.python.org/3.12/library/functions.html#sum).

The prior actual Python 3.8.5 replication is preserved under `evidence/python385_replication/`; all trace/metric fields matched the original main data exactly. The public fresh-run command uses actual Python 3.8.5 with no summation override, tolerance added to the controller, parameter retuning or case replacement.

## Completeness and integrity

`verify` reports available-data success and full-article coverage separately. `verify --require-complete-article` exits 2 while any declared original series is missing. Expected manuscript numbers are extracted from the copied DOCX, independently of the simulation datasets.

`integrity/manifest.json` covers the publication files, excluding itself, generated runs, restored caches and local environments. Its hashes detect changed bytes; they are not a digital signature or independent chronology service. The provided local protocol dates alone do not establish preregistration timing.

For GitHub, preserve `.gitattributes`: the original source ledgers include byte hashes and must not undergo automatic line-ending normalization. Raw gzip files are small enough for ordinary repository storage; the package does not require Git LFS. GitHub's [file-size limits](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github) apply to files uploaded separately, not to the uncompressed trajectory size.
