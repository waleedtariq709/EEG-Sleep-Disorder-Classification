# Archived results

These files summarize the original run. The figures and aggregate metrics were copied from the archive. The recorded configuration has portable placeholder paths.

| Location | Contents |
| --- | --- |
| [`metrics/`](metrics/) | Summary, per-class classification reports, confusion matrices and metrics in JSON |
| [`figures/`](figures/) | Confusion matrices, ROC and precision–recall curves, learning curves and comparisons |
| [`training_history/`](training_history/) | Aggregate metrics by epoch for the single model and each ensemble member |
| [`recorded_config.json`](recorded_config.json) | Parameters recorded during the archived run |

## Evaluation limitations

- The original feature scaler is fit before train, validation and test indices are created.
- Resampling with replacement can duplicate EEG segments before the split when a class has fewer than 2,500 eligible rows. The split uses segment rows and has no subject grouping.
- Ensemble members create new splits from the full set of segment rows. Their training or validation data can overlap with the test set used to report ensemble scores.

For a new benchmark, hold out subjects before preprocessing, fit the scaler and resample on training data only, and build every ensemble member from the same training partition. Report performance on the untouched subject-level test set after selecting the models.
