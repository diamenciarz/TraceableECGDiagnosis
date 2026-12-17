# Dataset migration

Stop the app before `ecgpipeline datasets migrate --apply`. A running viewer can hold record files open, and a delete that fails halfway leaves the published datasets and the id map in place.

1. `ecgpipeline datasets migrate --dry-run`
2. Read the counts, the mismatches, and the `label keys removed` block.
3. Stop the app.
4. `ecgpipeline datasets migrate --apply` with the exact `--accept-mismatch` flags the dry run printed.

If apply stops after publishing, the message names the map, what is still on disk, and the dry-run then apply commands to run again. Run those commands as printed. The apply line lists only mismatches that are still open; entries already in the map are not repeated. Do not delete `data/datasets`. A second apply finishes source removal for a record that is already published, whatever files remain in the source folder, when every leftover file matches the published copy. That includes a folder whose `label.json` or `signal.npy` is already gone. It also adds a quarantined record once that label validates. If any leftover file differs, apply exits non-zero, names the file and whether the source or the published copy differs, prints the backup tar path, and leaves the source folder in place. When the published copy differs, restore that published file from the tar. When the source differs, restore the source folder from the tar. A dry run prints a `leftover:` line for each partial folder. Apply lists each removed folder.

Offline evaluation readers and writers in this repo use `data/datasets/<dataset>/records/<id>`. The real `ecgpipeline datasets migrate --apply` on the production tree is still Stan's step; the steps above are unchanged.

`delineation_experiments.run_one` raises when the LUDB record is not under `data/datasets/ludb/records`. If `evaluate_recording` fails, including with `FileNotFoundError`, that record becomes an error row and keeps the labels already loaded. It does not refill them from the legacy `load_processed_record` path.
