# Source provenance and verification

The supplied source collection contains **219 text files** from the three original experiment roots. The original collection reports all three roots present, zero skipped files, zero collection errors, and `incomplete=false`. Its scope is source/configuration/documentation files; large artifacts and runtime output directories were outside that collection.

Every source file was checked against its SHA-256 value in the supplied manifest. The published tree retains **191 source files**. **28 numbered duplicate copies** have identical bytes to a retained file in the same directory; the path mapping preserves their identity in `provenance/source_files.json`. The archived Gesture snapshot remains separately available.

Twenty-five Python script strings were extracted from `EXPERIMENT`/`DIAGNOSTIC` assignments in the additional notebook. Extraction uses literal string decoding; these scripts retain the exact UTF-8 content used for hash comparison with saved evaluation metadata. The supplied `train_preserved_actions.py` and the previously decoded notebook trainer are also checked during packaging.

Historical notebook cells are included with saved outputs, execution counts, and transient metadata removed. They are source histories rather than a single prescribed run. Notebook source content is retained in its original cell order.

Available raw result files retain their original bytes. Descriptive repository filenames are mapped to source archive entries in `provenance/result_files.json`. `results/reported` contains separate, explicitly labeled summary transcriptions; their provenance differs from raw per-sample CSVs.

Publication verification covers:

- SHA-256 integrity of supplied code, extracted scripts, and selected raw results.
- Python syntax parsing of the published `.py` files and JSON parsing.
- Recalculation of available per-sample and aggregate spike summaries.
- N-Caltech101 selector partition sizes and intersections.
- Workbook export/reopening and plotting from saved values.

The packaging environment lacks PyTorch and SpikingJelly. Model inference, attack evaluation, and the existing torch-based unit tests require the documented experiment runtime. The verification report describes saved-file checks rather than a new scientific experiment.
