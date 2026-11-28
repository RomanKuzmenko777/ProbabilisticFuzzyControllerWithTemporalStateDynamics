# Local validation of the publication package

Validated on 27 November 2026 with the package's own freshly downloaded CPython 3.8.5 and NumPy 1.24.4, Windows x64. Native summation was unchanged.

| Check | Result |
|---|---|
| Public computational tests | 40/40 passed |
| Fresh main trajectories | 36/36 exactly matched original trace/metric fields |
| Fresh reset-factorial trajectories | 48/48 exactly matched |
| Fresh initial-calibration trajectories | 21/21 exactly matched |
| Fresh PFC rate-reference trajectories | 12/12 exactly matched |
| Total fresh trajectories | 117/117 exactly matched |
| Retained original byte inventory | 126/126 matched, including 26 unchanged kernel files |
| Upstream source snapshot | 15/15 original files matched |
| Article Table 5 | All 108 numeric entries matched |
| Article Tables 4 A and 6 A | Paired estimates and descriptive 95% bootstrap intervals matched |
| Full-article completeness | INCOMPLETE: four missing original series |

Full machine-readable reports are in [evidence/publication_validation](../evidence/publication_validation/). `fresh_execution/manifest_used.json` records exactly which file catalog was used for the new simulations; subsequent packaging documentation/validation reports do not change the numerical kernels or data. `manifest_reconciliation.json` and the archived inventory preserve the metadata version at execution; the test-discovery adaptation is now declared separately in `provenance/publication_changes.json`. `exact_hashes.json` records each fresh/reference trace and metric hash. The complete new local execution outputs remain outside the committed publication set; their numerical content is identical to the archived references and can be regenerated with `reproduce.py run --suite all-available`.

The strict completeness command was also exercised and correctly returned exit code 2. No missing original study was reconstructed or declared verified. The GitHub Actions configuration has not been executed remotely because this preparation did not publish a GitHub repository.
