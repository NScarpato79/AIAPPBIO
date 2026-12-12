"""Entry-point da riga di comando (`python -m medimaging`)."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import PipelineConfig
from .pipeline import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Traccia D — Pipeline MONAI Imaging Biomedico, ResNet50 vs ViT-B/16, Calibrazione, Grad-CAM/SHAP/LIME e MAP"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs",
        help="Cartella di destinazione per metriche, figure e artefatti del MONAI Application Package",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seme numerico per la riproducibilità deterministica",
    )
    args = parser.parse_args()

    cfg = PipelineConfig(seed=args.seed)
    run_pipeline(cfg=cfg, output_dir=Path(args.output))


if __name__ == "__main__":
    main()
