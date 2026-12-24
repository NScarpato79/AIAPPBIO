# Predizione della mortalità a 30 giorni

**Intelligenza artificiale per le applicazioni biomediche**

Traccia C · Matricola 0322500006 · Pacchetto Python `icu24`

## Inquadramento clinico e obiettivo dello studio

Il presente elaborato valuta la capacità predittiva di diversi modelli statistici e di apprendimento automatico nei pazienti adulti ancora degenti in terapia intensiva a 24 ore dall’ingresso. L’esito considerato è il decesso documentato nei 30 giorni successivi alla data della previsione. L’analisi retrospettiva è stata condotta sui dati di MIMIC-IV Clinical Database Demo 2.2.

Il confronto comprende il punteggio SOFA associato a regressione logistica univariata, Random Forest, XGBoost e la regressione logistica con regolarizzazione L1. Il classificatore di riferimento stima il rischio in base alla prevalenza dell’esito nel campione di addestramento. La metrica principale è il *Brier score*, che misura lo scarto quadratico medio tra le probabilità stimate e gli esiti osservati.

L’analisi di sensibilità esamina in quale misura le predizioni risentano dei dati mancanti. Per il SOFA si modifica il punteggio attribuito ai domini non osservabili. Per XGBoost si simula l’omissione di una variabile clinica alla volta.

## Riproducibilità dell’ambiente di calcolo

### Esecuzione dell’analisi a 24 ore

Il [Dockerfile](Dockerfile) definisce l’ambiente di calcolo in Python 3.11. Le versioni delle dipendenze sono specificate in [`requirements.txt`](requirements.txt) e [`constraints.txt`](constraints.txt). Il container esegue l’analisi su CPU con un utente privo di privilegi amministrativi.

I comandi documentati sono relativi alla directory `0322500006-tracciaC`. La prima esecuzione richiede Docker e una connessione a Internet per acquisire le dipendenze e le sette tabelle della demo.

```bash
docker build -t icu24:0322500006 .
docker run --rm icu24:0322500006
```

Il programma riporta a terminale le prestazioni dei modelli, il confronto tra le varianti del SOFA e gli effetti del mascheramento delle variabili cliniche. A partire da 140 soggiorni in terapia intensiva, la coorte finale comprende 85 pazienti, con 10 decessi documentati (11,8%).

### Esecuzione completa ed esportazione dei risultati

L’esecuzione completa in Bash o Zsh conserva le tabelle in `data/` e salva i risultati in `output/`. Entrambe le directory sono escluse dal versionamento Git. A ogni avvio si verifica l’impronta SHA-256 dei file e si scaricano le sole tabelle mancanti o con impronta difforme.

```bash
mkdir -p data output
docker run --rm --user "$(id -u):$(id -g)" \
  -v "$PWD/data:/tmp/icu24-demo" -v "$PWD/output:/out" \
  icu24:0322500006 python -m icu24 --full \
  --export /out/ICU24.zip --figures /out/figure --case 0
```

| Opzione | Funzione |
|---|---|
| `--cache DIR` | Specifica il percorso delle tabelle, organizzate nelle sottodirectory `hosp` e `icu`. Il percorso predefinito nel container è `/tmp/icu24-demo`. |
| `--full` | Riporta la selezione della coorte, le frazioni di dati mancanti, gli intervalli bootstrap, l’analisi per sottogruppi, l’importanza globale dei predittori e il confronto a 48 ore. |
| `--export FILE.zip` | Riunisce in un unico archivio nove file CSV di dati aggregati e il grafico delle prestazioni. |
| `--figures DIR` | Salva le curve ROC, precisione–richiamo e calibrazione in `prestazioni.png` e la copertura oraria dei parametri vitali in `copertura.png`. |
| `--case N` | In associazione a `--figures`, genera `shap_caso_N.png` con i contributi SHAP globali e individuali. L’indice decorre da zero. Il caso 0 è il primo paziente descritto nella sezione 6.1 della relazione (probabilità stimata del 14,6%). |

**Riservatezza dei dati.** Il grafico individuale è destinato alla sola consultazione locale ed è escluso dall’archivio ZIP. Omettendo `--case 0` si generano soltanto grafici aggregati. La cache e la directory contenente le figure individuali non vanno condivise.

## Disegno sperimentale e articolazione del codice

### Selezione della coorte e definizione dell’esito

L’estrazione mediante DuckDB raccorda le informazioni anagrafiche e di degenza di `patients` e `icustays` con le rilevazioni presenti in `chartevents`, `labevents`, `inputevents`, `outputevents` e `procedureevents`. L’elenco dei file e le rispettive impronte SHA-256 sono riportati in [`source.FILES`](icu24/source.py).

I criteri di inclusione si applicano al primo soggiorno in terapia intensiva di ciascun paziente. Una degenza breve non viene pertanto sostituita da un ricovero successivo di maggiore durata. Ai fini della predizione si considerano esclusivamente le misure effettuate a partire dall’ingresso e disponibili prima della previsione. L’istante di disponibilità coincide con il più tardivo tra il momento della misurazione e quello della registrazione.

La data di decesso è disponibile con risoluzione giornaliera. Si classificano come eventi positivi i decessi documentati tra il giorno +1 e il giorno +30 inclusi. I soggetti deceduti entro la data della previsione sono esclusi dalla coorte. In assenza di una data di morte, l’esito assume valore 0.

### Corrispondenza tra le sezioni della relazione e i moduli Python

L’esecuzione da terminale è gestita da [`icu24.__main__`](icu24/__main__.py). La funzione [`study.run(cache)`](icu24/study.py) riceve il percorso delle tabelle e restituisce i risultati a 24 ore nell’oggetto `Study`. Il confronto a 48 ore viene elaborato separatamente con `--full`.

| Sezioni | Moduli e funzioni | Procedura |
|---|---|---|
| 1.3–2.1 | [`source.extract`](icu24/source.py), [`coorte.sql`](icu24/sql/coorte.sql) | Selezione della coorte, determinazione dell’esito e verifica della disponibilità temporale dei rilievi. |
| 2.2, 4.1 | [`signals.hourly`](icu24/signals.py), [`build_features`](icu24/features.py) | Calcolo delle mediane orarie e propagazione dell’ultimo valore osservato per un massimo di due ore all’interno della stessa degenza. I 14 predittori escludono identificativi, esito e punteggio SOFA. |
| 3.1–3.3 | [`organ_data`](icu24/organs.py), [`reference`](icu24/reference.py), [`interfaccia.sql`](icu24/sql/interfaccia.sql), [`first_day_sofa.sql`](icu24/sql/first_day_sofa.sql) | Ricostruzione delle sei componenti del SOFA. I domini non osservabili restano distinguibili da quelli con punteggio nullo fino al calcolo del totale. |
| 4.2–5.1, 6.1 | [`validate`](icu24/validation.py), [`models.py`](icu24/models.py), [`protocol.py`](icu24/protocol.py), [`metrics.py`](icu24/metrics.py) | Selezione degli iperparametri nei fold interni e stima delle probabilità nei fold esterni. `Study.oof` raccoglie le predizioni fuori campione. `Study.shap` contiene il valore di base e i 14 contributi TreeSHAP di XGBoost, espressi in log-odds. |
| 5.2, 6.2, 8.2 | [`audit.py`](icu24/audit.py), [`mask_test`](icu24/study.py) | Analisi delle differenze appaiate (`deltas`), delle regole di imputazione del SOFA (`sensitivity`), dei sottogruppi (`groups`) e dell’omissione delle variabili nel test di XGBoost (`masking`). |
| 7.1–7.3 | [`paired_windows`](icu24/windows.py) | Confronto tra le due finestre di osservazione a parità di pazienti, esito, partizione dei fold e SOFA del primo giorno. |
| 9.1, 10.2 | [`archive`](icu24/export.py), [`charts.py`](icu24/charts.py) | Esportazione delle statistiche aggregate e generazione delle rappresentazioni grafiche. |

Per la simulazione su un profilo sintetico, la funzione [`scenario`](icu24/simulator.py) utilizza i cinque modelli XGBoost conservati in `Study.models`. Per ciascun fold restituisce la probabilità stimata prima e dopo l’omissione delle variabili indicate nel parametro `hidden`, con il relativo scarto in punti percentuali.

## Risultati sperimentali e prestazioni fuori campione

La validazione incrociata annidata prevede cinque fold esterni e tre interni, con stratificazione per esito a entrambi i livelli e seme iniziale pari a 3604. Le mediane per l’imputazione sono calcolate sui soli dati di addestramento di ciascun fold. Lo stesso criterio si applica alla standardizzazione dei predittori della regressione logistica L1. La selezione degli iperparametri si basa sulla minimizzazione del *Brier score* medio nei fold interni.

Le metriche sono state calcolate sulle 85 predizioni fuori campione per ciascuna strategia. L’esecuzione di riferimento è stata effettuata in Docker con Python 3.11.18 su CPU Linux ARM64.

| Strategia | AUC-ROC | AUC-PR trapezoidale | AP | ECE | Brier |
|---|---:|---:|---:|---:|---:|
| Prevalenza | 0,5000 | 0,5588 | 0,1176 | 0,0000 | 0,10381 |
| SOFA | 0,7467 | 0,3307 | 0,3637 | 0,0449 | 0,10118 |
| Random Forest | 0,4880 | 0,1195 | 0,1475 | 0,0777 | 0,10841 |
| XGBoost | 0,5493 | 0,1664 | 0,2087 | 0,0503 | 0,10633 |
| Logistica L1 | 0,4373 | 0,0663 | 0,1113 | 0,0517 | 0,12740 |

Per il SOFA, le metriche di discriminazione si riferiscono al punteggio grezzo. Il *Brier score* e l’*Expected Calibration Error* (ECE) sono calcolati sulle probabilità stimate mediante regressione logistica univariata, adattata sui dati di addestramento di ciascun fold esterno.

Nella coorte analizzata la prevalenza è costante nei cinque fold di addestramento. L’AUC-PR del classificatore di riferimento (0,5588) deriva dall’interpolazione trapezoidale tra la precisione convenzionale di 1 a richiamo nullo e la prevalenza a richiamo unitario. L’*Average Precision* (AP) coincide con la prevalenza osservata (0,1176).

### Analisi di sensibilità ed estensione della finestra di osservazione

**Disponibilità dei domini SOFA.** Soltanto 17 degli 85 pazienti presentano misurazioni sufficienti a valutare tutti e sei i domini. L’assegnazione di un punto per ciascun dominio assente, in luogo dello zero previsto dal protocollo primario, determina un incremento del *Brier score* da 0,10118 a 0,10254.

**Mascheramento delle variabili cliniche.** Tra le cinque variabili esaminate, l’omissione della creatinina determina la maggiore variazione delle predizioni di XGBoost, con uno scarto medio assoluto di 4,06 punti percentuali.

**Confronto a 48 ore.** Nei 53 pazienti ancora degenti a 48 ore si registrano 9 decessi. La previsione è fissata alla 48ª ora in entrambe le configurazioni. Si confrontano i dati delle prime 24 ore con quelli delle prime 48. Gli intervalli bootstrap delle differenze di *Brier score* includono lo zero per tutti e tre i modelli.

## Riscontro delle tabelle della relazione

I file CSV indicati nella tabella sono contenuti nell’archivio `output/ICU24.zip`. I risultati delle analisi a 48 ore e per sottogruppi sono riportati a terminale.

| Tabella | Fonte | Criterio di lettura |
|---|---|---|
| 1 | `coorte.csv` | I conteggi sono distinti per motivo di esclusione. Le categorie assenti nel file hanno frequenza nulla. |
| 2 | `lacune.csv` | Le frazioni di dati mancanti prima e dopo la propagazione sono moltiplicate per 100 per esprimerle in percentuale. |
| 3 | `domini.csv` | Per ciascuna componente del SOFA è riportato il numero di pazienti valutabili su 85. |
| 4 | `metriche.csv` | L’ECE è calcolato su cinque fasce di rischio con soglie fisse al 5%, 10%, 15% e 25%. La curva di calibrazione utilizza tre gruppi definiti per quantili. |
| 5 | `bootstrap.csv`, `sensibilita.csv` | Il Δ Brier si ottiene sottraendo dal valore del modello quello del SOFA. L’ultima colonna si riferisce alla variante con un punto per dominio assente. |
| 6 | `mascheramento.csv` | Lo scarto medio assoluto in punti percentuali riguarda i soli casi con misura disponibile. Il Δ Brier è calcolato sull’intera coorte, sottraendo il valore originale da quello successivo al mascheramento. |
| 7 | `--full` | Il Δ Brier corrisponde alla differenza tra il valore ottenuto con 48 ore di osservazioni e quello ottenuto con 24 ore. |
| 8 | `--full` | Il *Brier score* è stratificato per sesso registrato. Per le classi di età si applica la soppressione complementare descritta nella sezione 8.2. |
| 9 | Sezione 9.2 della relazione | La stima del rischio residuo deriva dalla valutazione qualitativa delle misure di mitigazione proposte. |

L’archivio comprende inoltre `regole.csv` per le varianti del SOFA e `shap_globale.csv` per la media dei contributi assoluti di ciascun predittore.

### Verifica del Δ Brier riportato nella Tabella 5

Per ciascun paziente si sottrae dall’errore quadratico di XGBoost il corrispondente errore del SOFA associato a regressione logistica. La media degli scarti con segno restituisce il Δ Brier. L’arrotondamento viene effettuato al termine del calcolo.

Con le sette tabelle già presenti in `data/`, il calcolo può essere ripetuto a rete disabilitata per entrambe le regole di imputazione del SOFA.

```bash
docker run --rm -i --network none --user "$(id -u):$(id -g)" \
  -v "$PWD/data:/tmp/icu24-demo:ro" icu24:0322500006 python - <<'PY'
from icu24.study import run

studio = run()
errori = studio.oof.sub(studio.y, axis=0).pow(2)
per_paziente = errori["XGBoost"] - errori["SOFA + logit"]
print(f"SOFA con 0 punti per dominio assente   {per_paziente.mean():+.5f}")
variante = studio.sensitivity.loc[1, "Δ XGBoost"]
print(f"SOFA con 1 punto per dominio assente   {variante:+.5f}")
PY
```

Si ottengono rispettivamente **+0,00515** e **+0,00378**. Il segno positivo indica un errore medio superiore per XGBoost. Per il confronto primario, l’intervallo al 95% stimato mediante 2.000 ricampionamenti bootstrap comprende lo zero. I modelli restano fissi durante il ricampionamento.

## Riscontro delle figure della relazione

L’esecuzione completa con `--figures /out/figure --case 0` salva tre file PNG in `output/figure/`. La tabella indica come risalire ai risultati rappresentati nelle sei figure della relazione.

| Figura | Fonte | Contenuto |
|---|---|---|
| 1 | `copertura.png` | Percentuale delle 85 degenze con un valore disponibile per ciascun segnale e per ciascuna ora, dopo la propagazione fino a due ore. La Tabella 2 riporta invece la quota complessiva di valori mancanti prima e dopo la propagazione. |
| 2 | `prestazioni.png`, primi due pannelli | Curve ROC e precisione–richiamo sulle 85 predizioni fuori campione. Per il SOFA si utilizza il punteggio grezzo. |
| 3 | `prestazioni.png`, terzo pannello | Probabilità media stimata e frequenza osservata nei gruppi di rischio definiti dai terzili di ciascun modello. |
| 4 | `bootstrap.csv` | Differenze di *Brier score* di Random Forest e XGBoost rispetto al SOFA con regressione logistica, con intervalli bootstrap al 95%. |
| 5A | `shap_globale.csv` e pannello sinistro di `shap_caso_0.png` | Otto predittori con la maggiore media dei valori assoluti dei contributi TreeSHAP sulle 85 predizioni. |
| 5B | Profilo sintetico predefinito di [`icu24.simulator.scenario`](icu24/simulator.py) | Il modello XGBoost del primo fold stima una probabilità del 3,4%. Per la figura si calcolano separatamente i contributi TreeSHAP di questo profilo. Il pannello destro di `shap_caso_0.png` riguarda invece il primo paziente della coorte. |
| 6 | Risultati a terminale con `--full` | Differenze appaiate di *Brier score* tra le finestre di 48 e 24 ore, con intervalli bootstrap al 95%. La previsione è fissata alla 48ª ora per gli stessi 53 pazienti. |

## Test unitari e di integrazione

Il primo comando esegue 35 test a rete disabilitata, indipendenti dalla disponibilità della demo. Il secondo esegue l’intera serie di 42 test, inclusi i sette controlli di integrazione sui dati di MIMIC-IV Demo.

```bash
docker run --rm --network none icu24:0322500006 python -m pytest -q --ignore=tests/test_demo.py
mkdir -p data
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/data:/tmp/icu24-demo" \
  -e ICU_DEMO=1 icu24:0322500006 python -m pytest -q
```

La seconda esecuzione riutilizza le tabelle in `data/` e scarica quelle eventualmente mancanti. Con la cache completa e verificata è possibile aggiungere `--network none` anche al secondo comando.

I test in [`test_cohort.py`](tests/test_cohort.py) verificano i limiti temporali dell’esito. In [`test_validation.py`](tests/test_validation.py) si controllano le soglie dell’ECE, la distinzione tra punteggio grezzo e probabilità e la corretta attribuzione delle predizioni ai modelli. Per tutti gli 85 pazienti, [`test_demo.py`](tests/test_demo.py) verifica che la sigmoide applicata alla somma del valore di base e dei 14 contributi TreeSHAP ricostruisca la probabilità stimata da XGBoost.

## Provenienza dei dati e limiti dello studio

Lo studio utilizza il dataset [MIMIC-IV Clinical Database Demo 2.2 di Johnson et al.](https://doi.org/10.13026/dp1f-ex47), distribuito da [PhysioNet](https://physionet.org/content/mimic-iv-demo/2.2/) con licenza ODbL 1.0. Le tabelle cliniche sono acquisite separatamente. Gli identificativi sono impiegati per il collegamento dei dati ed esclusi dall’insieme dei predittori.

La [query originale MIT-LCP per DuckDB](https://github.com/MIT-LCP/mimic-code/blob/e3e0310d9ad49dfba7947f630a55e4c7fdfa68f2/mimic-iv/concepts_duckdb/firstday/first_day_sofa.sql) è inclusa nel repository con la relativa [licenza MIT](icu24/sql/LICENSE). Il test di integrità ne verifica la corrispondenza con l’oggetto Git originale. Le viste definite in `interfaccia.sql` ricostruiscono gli ingressi della query a partire dai dati disponibili nella finestra di studio. Il codice di procedura 225792 identifica la ventilazione invasiva.

Per l’attribuzione di 1 o 2 punti al dominio respiratorio, la query utilizza il valore minimo del rapporto PaO₂/FiO₂ rilevato in assenza di ventilazione invasiva. La variante Python implementata in `organs.py` considera il minimo complessivo. Le differenze osservate riguardano il solo dominio respiratorio e interessano 10 pazienti su 85.

La provenienza monocentrica dei dati, la selezione della coorte e il numero contenuto di eventi limitano la generalizzabilità delle stime. Lo studio ha finalità didattiche ed è circoscritto alla validazione interna. I risultati ottenuti non consentono l’impiego dei modelli nella pratica clinica.
