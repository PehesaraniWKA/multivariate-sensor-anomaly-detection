# MetroPT-3 raw dataset

## Dataset name

**MetroPT-3 Dataset** (Air Production Unit / air compressor multivariate time series)

## Official source

https://archive.ics.uci.edu/dataset/791/metropt+3+dataset

## Expected files (already present locally)

| File | Role |
|------|------|
| `MetroPT3(AirCompressor).csv` | Primary raw multivariate time-series table |
| `Data Description_Metro.pdf` | Official attribute / failure-report documentation |

## Verified local size

- `MetroPT3(AirCompressor).csv`: **218,300,507 bytes** (~209 MiB)
- Verified present under `data/raw/` on **2026-09-18**

## Manual acquisition (only if missing)

Download the official UCI archive and place the CSV here with the exact name above:

https://archive.ics.uci.edu/static/public/791/metropt+3+dataset.zip

Do **not** substitute another dataset. Do **not** commit the CSV.

## Licensing / usage notes

- Follow terms on the UCI MetroPT-3 page; cite the MetroPT-3 authors/papers from the accompanying PDF.
- The CSV is **unlabeled**. Failure windows come from `Data Description_Metro.pdf`, not from fabricated labels.

## Inspection

```bash
poetry run python scripts/inspect_metropt3.py
```
