# Traccia D — Classificazione di Imaging Biomedico e Deployment Clinico

**Studente:** Michele De Rose — **Matricola:** `0322500130`  
**Insegnamento:** Intelligenza Artificiale per le Applicazioni Biomediche (Università San Raffaele - Roma)

## Contenuto del Progetto

Implementazione modulare in Python 3.11 della pipeline richiesta per la **Traccia D**:

1. **Data Loading, Quality Control, Conformità GDPR e Data Augmentation con MONAI** (`src/medimaging/data.py`): caricamento del benchmark reale **MedMNIST — PneumoniaMNIST**, controlli automatici di qualità all'ingresso, pseudonimizzazione HMAC-SHA256 con verifica del $k$-anonimato, split stratificato a livello di paziente (`StratifiedGroupKFold`) e pipeline di trasformazioni deterministiche/stocastiche tramite `monai.transforms`.
2. **Addestramento e Confronto CNN vs Vision Transformer** (`src/medimaging/models.py`, `src/medimaging/training.py`): confronto su Test Set indipendente tra **ResNet50** (Transfer Learning con *Progressive Unfreezing*) e **ViT-B/16** (`timm`, interpolazione bicubica degli embedding posizionali 2D, *Layer-wise Learning Rate Decay* e *Progressive Resizing*), ottimizzati con *Focal Loss* e *AdamW*.
3. **Analisi della Calibrazione e Spiegabilità Post-Hoc** (`src/medimaging/calibration.py`, `src/medimaging/explainability.py`, `src/medimaging/fairness.py`): diagramma di calibrazione (*Reliability Diagram*), Brier Score, ECE, intercetta/pendenza di calibrazione; visualizzazione delle regioni rilevanti tramite **Grad-CAM** (`monai.visualize.GradCAM`), **SHAP** (`GradientExplainer`) e **LIME** (`LimeImageExplainer`); valutazione dei bias per sottogruppi demografici e scanner.
4. **MONAI Application Package (MAP) Containerizzato** (`src/medimaging/map_app.py`, `Dockerfile`): esportazione del modello in TorchScript, generazione dei manifest `app.json` e `pkg.json`, catena di operatori per l'interazione con nodo PACS simulato (lettura istanze DICOM `.dcm` e scrittura di referti strutturati DICOM SR `.dcm` / `.json`).

## Configurazione Rapida ed Esecuzione

### Ambiente Virtuale Python (Opzione A)

```bash
python -m venv .venv
# Windows (PowerShell): .\.venv\Scripts\Activate.ps1
# Linux / macOS:        source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

### Ambiente Conda (Opzione B)

```bash
conda env create -f environment.yml
conda activate medimaging-tracciaD
```

### Test Unitari, Pipeline ed Esecuzione Container MAP

```bash
# 1. Esecuzione dei test unitari
pytest tests -v

# 2. Esecuzione completa della pipeline su PneumoniaMNIST
python -m medimaging --output outputs --seed 42

# 3. Esecuzione del MONAI Application Package (MAP) su PACS simulato
python -m medimaging.map_app --input outputs/map_deployment/pacs_inbox --output outputs/map_deployment/pacs_outbox --model outputs/map_deployment/model_deployment.ts

# 4. Build ed esecuzione containerizzata con Docker (richiede Docker Desktop/Engine avviato)
docker build -t medimaging-map .
docker run --rm -v "${PWD}/outputs:/var/monai/output" medimaging-map
```
