# Predizione della mortalità a trenta giorni in terapia intensiva

Gradio consente di riprodurre lo studio sul MIMIC-IV Clinical Database Demo v2.2, esplorare i risultati e provare il modello su misure fittizie. Il protocollo standard confronta regressione logistica L1, Random Forest e XGBoost a sei ore dall’ingresso in terapia intensiva. A ventiquattro ore ripete il confronto includendo il SOFA. Il modello ha finalità dimostrativa.

## Avvio locale con Docker Compose

Scaricare ed estrarre il repository, quindi aprire un terminale nella cartella `0322500142_tracciaC`, dove si trova `compose.yaml`. L’immagine Docker include Python 3.11, Gradio, XGBoost per CPU e le altre dipendenze. [Codice sorgente in formato ZIP](https://github.com/cyborg-ai-git/AIAPPBIO/archive/refs/heads/main.zip)

```bash
docker compose up --build -d --wait icu-demo
```

Quando il servizio è pronto, aprire Gradio nel browser. La prima schermata è **Settings**. Al primo accesso la preparazione del protocollo standard prosegue mentre la GUI è aperta. Il volume `icu-workspace` conserva la cache verificata, i modelli e le analisi tra i riavvii. Le cartelle aggiuntive scelte in **Settings** si trovano in `progetti/<PROJECT_FOLDER>/` nel volume. [Interfaccia locale di Gradio](http://127.0.0.1:7860/)

Per controllare lo stato del servizio e leggere i messaggi più recenti, eseguire i comandi seguenti.

```bash
docker compose ps
docker compose logs --tail=80 icu-demo
```

Per arrestare il servizio conservando i dati, eseguire `docker compose down`.

## Verificare codice e risultati con Docker

Dalla stessa cartella, questo comando esegue la pipeline da terminale, verifica i risultati scientifici e avvia i test con il rapporto di copertura. Funziona anche con la GUI spenta.

```bash
docker compose run --build --rm verifica
```

Il container di verifica riusa le otto tabelle nella cache della GUI e scarica quelle mancanti o con impronta SHA-256 errata. Ricalcola il protocollo standard in una cartella temporanea, confronta le metriche con le predizioni esportate e controlla i sei domini SOFA. La suite termina con il numero di test superati e la copertura. Per conservare le figure e le tabelle di un’analisi, selezionare **Risultati → Scarica figure e tabelle (.zip)** nella GUI. [Origine dei dati e licenze](./DATA_MANIFEST.md)

## Aprire la GUI da Google Colab

1. Aprire il notebook in Google Colab e selezionare il runtime Python standard su CPU. [Notebook in Colab](https://colab.research.google.com/github/cyborg-ai-git/AIAPPBIO/blob/main/0322500142_tracciaC/elaborato_0322508INGINF05II_0322500142_gradio.ipynb)
2. Selezionare **Runtime → Esegui tutto** e autorizzare il collegamento a Google Drive. La cella **Avvio di Gradio** recupera lo script di avvio e la GUI dal branch `main` di `cyborg-ai-git/AIAPPBIO` e utilizza le librerie già presenti nel runtime. Con Drive già collegato, è sufficiente rieseguire questa cella per caricare gli aggiornamenti, anche da una copia del notebook salvata su Drive.
3. Nell’ultima cella, **Anteprima Gradio nella cella** mostra la scheda **Settings** tramite la porta privata del runtime e il proxy HTTPS di Colab. Si può usare subito la GUI senza inserire credenziali Gradio. Per aprirla in una scheda separata, selezionare **URL remoto di Gradio** e accedere con il nome utente `gradio` e la password temporanea mostrata nella cella. Entrambi gli accessi utilizzano la stessa cartella Drive. Mantenere connesso il runtime.
4. Su Drive, la cartella `elaborato_0322508INGINF05II_0322500142/` contiene `cache/` per le tabelle verificate e `analisi/` per le esecuzioni concluse. Alla riapertura, il notebook riutilizza i file integri.

## Usare Gradio

### 1. Iniziare da Settings

La GUI si apre su **Settings**. Per consultare il protocollo standard, selezionare **Risultati**. Per avviare un’analisi, indicare la cartella del progetto e il nome dell’esecuzione. Per una previsione a quattro ore, impostare **Nome dell’analisi** su `confronto_4h`, **Finestra precoce (ore)** su `4` e **Propagazione massima (ore)** su `0`. Quest’ultimo valore disattiva il riuso dell’ultima misura nelle ore successive. Il confronto con il SOFA resta a 24 ore.

Nei pannelli sono modificabili i parametri di validazione e bootstrap, imputazione, modelli, calibrazione, TreeSHAP, risoluzione dei grafici e limiti dei segni vitali. Selezionare **Esegui analisi** per avviare il calcolo. Sopra il pulsante compare una barra con la percentuale e l’operazione in corso, ad esempio il download di una tabella o l’addestramento di un modello in uno specifico fold. Se la preparazione iniziale è ancora in corso, la barra ne mostra l’avanzamento e segnala che l’analisi richiesta è in coda. All’avvio dell’analisi, la percentuale si riferisce al nuovo calcolo. Al termine, Gradio apre **Risultati**. Il menu **Analisi salvata** contiene la nuova esecuzione e il protocollo standard. Per ripetere il calcolo con i valori iniziali, selezionare **Ripristina parametri standard** e poi **Esegui analisi**.

![Scheda Settings con la finestra precoce, i parametri di validazione, i pannelli avanzati e i pulsanti di esecuzione](./docs/immagini/03-settings.png)

![Barra sopra Esegui analisi con la percentuale e la fase in corso](./docs/immagini/05-avanzamento.png)

### 2. Aprire un’analisi

Al primo accesso Gradio scarica le otto tabelle pubbliche, verifica le impronte SHA-256 e calcola il **Protocollo standard**. Agli accessi successivi, la scheda **Risultati** mostra l’analisi salvata più recente. Per riprodurre l’esempio, selezionare **Protocollo standard** nel menu **Analisi salvata**.

I riquadri mostrano 97 pazienti eleggibili a 6 ore, con 12 decessi nei 30 giorni successivi, e 85 pazienti eleggibili a 24 ore, con 10 decessi. Si tratta di due finestre di osservazione dello stesso studio. I parametri di ciascuna esecuzione sono riportati in **Protocollo applicato**.

![Scheda Risultati con il selettore dell’analisi e i conteggi delle coorti a 6 e 24 ore](./docs/immagini/01-risultati.png)

### 3. Leggere i grafici ed esportare i risultati

In **Risultati → Figure**, selezionare un gruppo per visualizzare la prima figura. Le miniature consentono di passare alle altre figure del gruppo. **Tutte** mostra i sette grafici generati dalla pipeline Python per l’analisi selezionata. Il formato SVG permette di ingrandire assi e curve mantenendoli nitidi. Per le analisi salvate con soli PNG, la galleria mostra le immagini disponibili. Per ottenere anche gli SVG, avviare una nuova esecuzione con **Esegui analisi**.

| Gruppo | Grafici disponibili |
| --- | --- |
| **Coorte e dati** | Selezione dei pazienti, copertura oraria dei segni vitali e predittori mancanti |
| **Prestazioni** | Curve ROC, precisione-richiamo e calibrazione nella finestra precoce, più il confronto tra modelli e SOFA a 24 ore |
| **Interpretabilità** | Contributi TreeSHAP globali e spiegazione di un singolo caso. I contributi sono espressi in log-odds del modello XGBoost finale |

![Galleria filtrata su Interpretabilità con il grafico TreeSHAP globale ingrandito](./docs/immagini/02-grafico-shap.png)

La sezione **Metriche** riporta le prestazioni sulle predizioni dei pazienti esclusi dall’addestramento del rispettivo fold e gli intervalli bootstrap al 95%. **Completezza SOFA** indica quanti domini erano osservati al momento del confronto a 24 ore. Per le nuove analisi, **Scarica figure e tabelle (.zip)** esporta i sette grafici in formato SVG e PNG nella cartella `figures/`, nove tabelle CSV e il riepilogo `summary.json`.

### 4. Provare il modello su misure fittizie

Selezionare **Protocollo standard** e aprire **Caso dimostrativo**. La tabella contiene una riga per ora, a partire da `0`. Inserire età, sesso registrato e osservazioni orarie. Lasciare vuote le celle relative alle misure mancanti.

| Colonna | Misura | Unità |
| --- | --- | --- |
| `heart_rate` | Frequenza cardiaca | battiti/min |
| `sbp` | Pressione arteriosa sistolica non invasiva | mmHg |
| `resp_rate` | Frequenza respiratoria | atti/min |
| `spo2` | Saturazione periferica di ossigeno | % |
| `map` | Pressione arteriosa media invasiva | mmHg |

Selezionare **Calcola stima dimostrativa**. Con le sei righe precompilate, 65 anni e sesso F, il modello standard restituisce **29,7%**. **Qualità dei dati** indica quanti predittori aggregati richiedono imputazione. La stima serve a provare il funzionamento del modello su un caso fittizio.

![Caso dimostrativo con sei righe di esempio, stima del 29,7% e indicatore della qualità dei dati](./docs/immagini/04-caso.png)

## Codice

| Moduli in `src/icu_course/` | Funzione |
| --- | --- |
| `settings.py`, `ui.py`, `studio.py` | Protocollo condiviso, controlli Gradio, esecuzioni e download |
| `data.py`, `pipeline.py`, `sofa.py`, `sql/` | Integrità dei dati, selezione della coorte, predittori e punteggio SOFA |
| `modeling.py`, `figures.py` | Validazione annidata per paziente, bootstrap e figure |
| `inference.py`, `cli.py` | Compatibilità del modello, predizione e analisi da terminale |
