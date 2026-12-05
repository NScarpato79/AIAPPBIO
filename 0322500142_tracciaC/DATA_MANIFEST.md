# Manifest dei dati

Origine: Johnson A et al., MIMIC-IV Clinical Database Demo v2.2, PhysioNet, DOI 10.13026/dp1f-ex47.
URL: https://physionet.org/content/mimic-iv-demo/2.2/
Licenza: Open Data Commons Open Database License v1.0 (`data/mimic-iv-demo-2.2/LICENSE.txt`).

File utilizzati e SHA-256 pubblicati da PhysioNet:

| File | SHA-256 |
|---|---|
| hosp/admissions.csv.gz | 910b9f160ffdf1e08ea673585393f347c773ccc87d66875c627584a903ae8493 |
| hosp/patients.csv.gz | 59dcc6cd8450ddf03ad32cc7d76e41caa4c9633541715987f590c74835cf6fae |
| icu/icustays.csv.gz | e05e81aa52a3022e522b6832a898101a69b84e64c17bb344d819e458d5bc21b3 |
| icu/chartevents.csv.gz | 90f096ad3db847ed1aaec073f8d86053c51fea7b616d3b046410e030f083d560 |
| icu/d_items.csv.gz | 1690467a822345226a041c1149237c418aa60098c6b699fb4cef64d73588a01f |
| hosp/labevents.csv.gz | d51a4cf1ea63245abe7d544b0d50a928e9ee2ec5eb9a5ce85500aed0bd6c6dfc |
| icu/inputevents.csv.gz | 69597dca47e554e16645ca505167e9f39b07c1724e915ba54ccfb40f5fa0078a |
| icu/outputevents.csv.gz | 3bcf68adaa11070d6c24e13d4bfaaf718606cd33b0df7f28e0de240c357a869e |

Il notebook verifica gli hash prima dell'analisi. Gli identificativi sono deidentificati dal fornitore; questo non autorizza l'uso o la condivisione del MIMIC-IV integrale, che richiede credenziali e DUA.


Per il SOFA si usano 21 query DuckDB del progetto MIT-LCP mimic-code, incluse in ordine di dipendenza. Il filtro sulle tabelle di ingresso è specifico di questo studio. La licenza MIT è inclusa in `src/icu_course/sql/LICENSE.txt`. [Sorgenti della revisione utilizzata](https://github.com/MIT-LCP/mimic-code/tree/e3e0310d9ad49dfba7947f630a55e4c7fdfa68f2/mimic-iv/concepts_duckdb)
