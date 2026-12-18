# CICIDS2017 dataset and storage

## Verified source

- Dataset documentation: https://www.unb.ca/cic/datasets/ids-2017.html
- Official download form linked by the documentation: https://cicresearch.ca/CICDataset/CIC-IDS-2017/
- CSV archive identified by the institution: `MachineLearningCSV.zip`.
- CSV schema description: labeled CICFlowMeter network flows with more than 80 flow features; labels include benign traffic and attack traffic. The official page describes captures from July 3–7, 2017.
- The five raw capture days are described as 11.0 GB, 11 GB, 13 GB, 7.8 GB, and 8.3 GB. These are capture-day sizes, not verified sizes for the CSV archive.

## Supplied archive verification

The user supplied `MachineLearningCSV.zip` (235,102,953 bytes). Its ZIP CRC check passed for all eight CSV members. The members decompress to 884,645,759 bytes total. This verifies archive integrity, not authenticity against a publisher-provided checksum (none was available on the download page). The official form returned a server error during the initial project preparation; the supplied archive allowed the sample to be prepared without substituting data.

| CICIDS2017 CSV member | Compressed bytes | Extracted bytes |
|---|---:|---:|
| Monday-WorkingHours.pcap_ISCX.csv | 52,891,939 | 176,927,918 |
| Tuesday-WorkingHours.pcap_ISCX.csv | 39,026,474 | 135,078,995 |
| Wednesday-workingHours.pcap_ISCX.csv | 59,764,995 | 225,166,395 |
| Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv | 14,922,144 | 52,023,263 |
| Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv | 20,407,406 | 83,102,436 |
| Friday-WorkingHours-Morning.pcap_ISCX.csv | 16,599,123 | 58,316,725 |
| Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv | 13,281,038 | 76,906,168 |
| Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv | 18,207,604 | 77,123,859 |

The supplied ML CSV schema has 79 source columns across 15 labels. The prepared sample has 78 numeric model features plus `Label` and the provenance field `Source File` (80 columns total). These ML CSVs do not contain Source IP or Destination IP fields, so endpoint-level IP graph entities and Neo4j ingestion cannot be populated from this archive variant. The app can still export flow/attack GraphML.

Keep the original ZIP separately as appropriate and extract its CSVs to Drive at `MyDrive/INTRASEC/raw/`. Do not commit dataset files.

## Supported workflows

1. Upload multiple CSV files using the notebook's Colab upload cell. Files are copied to the Drive `raw/` folder.
2. Place extracted CSVs in the configured Drive `raw/` folder and run the loading cell.

The backend discovers nested CSVs, normalizes column whitespace, combines multiple files, offers chunked reads, removes non-finite values, coerces feature columns to numeric, and caps interactive model runs at a configurable row count. Raw files are not modified. Processed files and outputs have separate directories.

## Persistent Drive layout

```text
MyDrive/INTRASEC/
  raw/             original CICIDS2017 CSV inputs
  processed/       optional cleaned data exports
  models/          joblib models and metrics JSON
  results/         evaluation outputs
  graphs/          GraphML exports
  reports/         generated PDF reports
  visualizations/  PNG charts
```

Colab temporary state lives under `/content/intrasec_runtime` and can be lost at disconnect. Persistent outputs use Drive. Always check available Drive quota before copying large source archives; the notebook reports sizes of supplied files and avoids automatic downloads.

## Prepared compact sample

A compact combined sample has been prepared from the user-provided `MachineLearningCSV.zip`: `cicids2017_combined_sample.csv`. It contains 141,538 rows, 80 columns, represents all eight CSV members and 15 label classes, and is about 54.27 MB (51.75 MiB). Approximately 5% was sampled within each file and label group with a fixed seed, retaining at least one row from each nonempty group. The `Source File` field records provenance. The output is an imbalanced sample, not a balanced dataset. A Unicode replacement character present in three Web Attack labels was normalized to a hyphen.

To use it, download the prepared CSV from the conversation and either upload it in the notebook's dataset cell or place it in `MyDrive/INTRASEC/raw/`. Set the notebook upload switch off when using the Drive folder. The notebook reads the full prepared sample by default.
