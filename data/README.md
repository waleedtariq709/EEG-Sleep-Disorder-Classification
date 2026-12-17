# Input data

Put one numeric, headerless CSV file per class in this folder. Each row is one prepared EEG segment and each column is a consecutive sample within that segment. Use the same number of samples per row across classes. The training loader filters near-flat segments and the feature extraction code uses a 256 Hz sampling-rate default.

| Example filename | Class |
| --- | --- |
| `bal_healthy.csv` | Healthy |
| `bal_ins.csv` | Insomnia |
| `bal_narco.csv` | Narcolepsy |
| `bal_nfle.csv` | Nocturnal frontal lobe epilepsy |
| `bal_plm.csv` | Periodic limb movements |
| `bal_rbd.csv` | REM sleep behaviour disorder |
| `bal_sdb.csv` | Sleep-disordered breathing |

The filenames must start with the prefixes shown above. The archive identified the experiment as CAP and supplied the training code and results. To reproduce the work, use your prepared CAP EEG files and record the data source, channel selection, resampling, segmentation and subject IDs used to create them. Keep EEG recordings and prepared per-segment files outside version control.
