# Provenance of the publication materials

The publication preparation retained the six article/supporting study kernels and their Python import closure. The 26 retained `src/` files have the original bytes. Configurations and directly referenced historical inputs are preserved so the original source ledgers remain checkable. Unrelated robot experiments, broad search outcomes, old manuscript layouts, temporary outputs, Python environments and bytecode caches are outside the publication file set.

`provenance/retained_original_files.json` records the original retained paths and SHA-256 hashes. `dependency_closure.json` records the selection basis. One new temporal-bank test module retains six relevant kernel tests from an older mixed-purpose test file; its source hash and chosen tests are recorded in `adapted_tests.json`. Public test selection changes discovery, not numerical models.

## Original upstream source

The original source profile pins [VirtualActuator](https://github.com/RomanKuzmenko777/VirtualActuator) to commit `2c749366a9f94cf1b7c99bef59c6f7c88271a090`. `source_materials/manifest.json` contains its tracked-file inventory and Windows working-tree byte hashes. The original tracked files use CRLF, although Git objects use normalized LF.

`VirtualActuator.snapshot.zip` preserves the exact original working-tree bytes. `VirtualActuator.bundle` preserves the Git objects/refs needed to authenticate the pinned commit offline. `prepare` verifies each snapshot file against the original source manifest, restores the source tree and rebuilds local Git metadata from the bundle with `core.autocrlf=true`. It then checks origin, commit and clean status. The frozen source auditor continues to run unchanged. No provenance function is mocked or replaced.

Both archives are versioned; the expanded `source_materials/VirtualActuator/` tree and its `.git` directory are generated caches. They are excluded from the publication file catalog and `.gitignore` prevents accidental nested-repository publication.

## Original numerical evidence

Raw JSONL files are stored as deterministic gzip archives with unchanged uncompressed bytes. The catalog in `integrity/compressed_data.json` records compressed and uncompressed SHA-256 hashes and lengths. `prepare` refuses to replace an existing expanded file with different contents. Smaller CSV/JSON protocols and original review records are retained verbatim.

Original automated technical audits record what those scripts checked at the time. They are not represented as external peer reviews. Some archived development ledgers refer to wider historical research inventories that are intentionally outside this article package. The public integrity checker validates the publication catalog and available article evidence; it does not certify excluded research histories.

The initial calibration's failed eligibility result and the revision to a common-gamma confirmation criterion are retained. Confirmatory and post-experimental studies are distinguished in the original notes and coverage table. A new execution on the same seeds is a reproduction, not an independent confirmation sample.

## Evidence gaps

Four later series in the supplied manuscript have no supplied original protocol, implementation and complete raw output. They are listed as missing in `paper/coverage.json`; their target numbers remain in the manuscript/extracted target file only. The package does not fabricate historical observations, silently fill these gaps or declare the complete article verified.

## Attribution and rights metadata

The source profile URL, pinned commit and original source notices are retained. The manuscript is the user-supplied source document, copied without editing. No new repository-wide license, publication DOI, repository URL or author identity has been invented. Final citation and licensing choices remain author metadata to supply when publishing.
