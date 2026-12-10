# Projeto de Detecção e Análise de Pluma

Fluxo computacional reprodutível desenvolvido para a disciplina de Modelagem Computacional (Profa. Raquel Lobosco), combinando detecção de plumas com **YOLO**, segmentação assistida por **SAM**, avaliação de **super-resolução (Swin2SR)** e integração meteorológica com **Copernicus ERA5**.

## Estudo de caso
* **Evento:** Incêndio industrial na fábrica da Inylbra — Jacareí/SP (`lat -23.2710`, `lon -45.9508`)
* **Data/Hora:** 23/10/2026 às 14:30 BRT (`17:30 UTC`)

## Notebooks em ordem de execução
1. `01_preparacao_dados.ipynb` — Estrutura de pastas e registro de metadados em UTC
2. `02_treino_yolo.ipynb` — Divisão controlada, treinamento do detector YOLO e validação
3. `03_analise_imagens_sam.ipynb` — Segmentação assistida por SAM e extração de atributos visuais
4. `04_super_resolucao.ipynb` — Experimento controlado Original vs. Baixa Resolução vs. Super-Resolução (Swin2SR)
5. `05_era5_meteorologia.ipynb` — Extração e alinhamento espaço-temporal de vento (`u10`, `v10`) e temperatura (`t2m`, `d2m`) do Copernicus ERA5

> **Nota de reprodutibilidade:** Vídeos brutos e pesos de modelos base (`sam_b.pt`) não estão versionados por limite de tamanho; eles são baixados automaticamente pelos notebooks. Configure suas próprias chaves de API (Roboflow e Copernicus CDS) antes de reexecutar.
