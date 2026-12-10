# Detecção, Segmentação e Análise Meteorológica de Pluma de Fumaça

Projeto de Modelagem Computacional estruturado de forma reprodutível combinando detecção de objetos (**YOLOv8n**), segmentação assistida (**SAM**), avaliação controlada de **super-resolução (Swin2SR)** e integração com dados meteorológicos de reanálise (**Copernicus ERA5**).

## 1. Estudo de Caso e Metadados

* **Evento:** Incêndio industrial na fábrica da Inylbra — Jardim Califórnia, Jacareí/SP
* **Coordenadas:** Latitude `-23.2710°`, Longitude `-45.9508°` (incerteza espacial estimada: `±200 m`)
* **Data e horário:** `23/10/2026` às `14:30 BRT (UTC-3)` → **`2026-10-23T17:30:00Z` (UTC)** (incerteza temporal estimada: `±15 min`)
* **Captura:** Imagens diurnas à distância obtidas por câmera de celular (`pluma1.jpg` e `pluma2.jpg`), com azimute da câmera desconhecido e sem calibração geométrica.
* **Definição adotada de pluma:** Pluma densa de fumaça preta/escura gerada por incêndio industrial.

## 2. Estrutura do Repositório e Ordem de Execução

1. `01_preparacao_dados.ipynb` — Organização de diretórios e registro de metadados (`data/metadata.csv`).
2. `02_treino_yolo.ipynb` — Divisão controlada treino/validação (`seed=42`, `configs/split_treino_valid.csv`), treinamento do detector `yolov8n.pt` e validação.
3. `03_analise_imagens_sam.ipynb` — Inferência YOLO + segmentação assistida por SAM (`sam_b.pt`) e extração dos atributos visuais em `pluma1.jpg` e `pluma2.jpg`.
4. `04_super_resolucao.ipynb` — Experimento controlado comparando imagens **Original × Baixa Resolução (LR 4× menor) × Super-Resolução (Swin2SR 4×)**.
5. `05_era5_meteorologia.ipynb` — Download via CDS API e alinhamento espaço-temporal de vento a 10 m (`u10`, `v10`), temperatura (`t2m`) e ponto de orvalho (`d2m`) do **Copernicus ERA5**.

> **Reprodutibilidade:** As configurações de treino, divisão dos dados, super-resolução e requisição ao ERA5 estão salvas em `configs/`. Vídeos brutos e o peso base do SAM (`sam_b.pt`) não são versionados devido ao limite de tamanho do GitHub (o peso do SAM é baixado automaticamente pelo notebook). Configure suas próprias credenciais do Roboflow e do Copernicus CDS para reexecutar o fluxo completo.

---

## 3. Análise dos Resultados

### 3.1 Treinamento e Validação do Detector (YOLOv8n)

O detector foi treinado a partir de `yolov8n.pt` sobre o dataset público `smoke-2` (**747 imagens** divididas com `seed=42` em **598 treino / 149 validação**), por **50 épocas** (`imgsz=640`, `batch=16`, `deterministic=True`, `fliplr=0.5`, `flipud=0.0`, `hsv_v=0.4`, `scale=0.5`, `degrees=5.0`).

| Marco do Treinamento | Época | Precisão | Recall | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|---:|
| Melhor `mAP@50` | 41 | 0,7256 | 0,6737 | **0,7211** | 0,4873 |
| Última época | 50 | **0,7791** | 0,6483 | 0,7159 | **0,5021** |

![Curvas de treinamento e validação do YOLOv8n](models/yolo_pluma_v1/results.png)


### 3.2 Segmentação Assistida (SAM) e Atributos Visuais

Usando as caixas delimitadoras do YOLO como *prompt* para o SAM (`sam_b.pt`), foram extraídos os atributos aparentes (em pixels e proporção da imagem, sem conversão métrica por ausência de calibração de câmera) para as duas imagens do incêndio:

| Imagem | Resolução (px) | Conf. YOLO | Área aparente (px) | Proporção da imagem | Largura × Altura (px) | Razão L/A | Centroide $(u, v)$ (px) | Orientação principal |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pluma1.jpg` | 392 × 397 | 0,8542 | 40.953 | 26,32% | 371 × 235 | 1,58 | (116,51; 205,92) | −22,79° |
| `pluma2.jpg` | 387 × 382 | 0,7066 | 45.411 | 30,72% | 219 × 277 | 0,79 | (99,61; 137,94) | +76,08° |

![Revisão visual das caixas YOLO e máscaras SAM em pluma1.jpg e pluma2.jpg](outputs/figures/revisao_mascaras_sam_imagens.png)

![Comparação gráfica dos atributos visuais extraídos pelo SAM](outputs/figures/comparacao_atributos_imagens.png)


**Diagnóstico de falha no vídeo bruto (`atributos_temporais_inylbra.csv`):**
Nos 12 quadros extraídos do vídeo original de celular (`1080×2338 px`), o detector gerou de 3 a 4 caixas por quadro e travou consistentemente (`conf = 0,835–0,840`) na **barra preta inferior (*letterboxing*)** do vídeo: `largura = 1078 px` (~100% da largura), `altura = 871 px`, `área ≈ 931.730–932.076 px` (`36,9%` da tela), `centroide v ≈ 1902,4 px`, `orientação ≈ 0,00°`, `IoU consecutivo = 0,9991–0,9998` e deslocamento aparente $|\Delta c_t| \le 0,15\text{ px/s}$. Esse resultado evidenciou a sensibilidade do detector a regiões pretas artificiais no enquadramento e motivou a concentração da análise principal nas imagens limpas (`pluma1.jpg` e `pluma2.jpg`).

![Revisão visual SAM no vídeo bruto](outputs/figures/revisao_mascaras_sam.png)

![Série temporal aparente no vídeo bruto](outputs/figures/evolucao_temporal_pluma.png)


### 3.3 Experimento de Super-Resolução (Swin2SR)

Cada imagem foi reduzida em `4×` (`~98×98 px`) para simular captura em baixa resolução (`LR`) e reconstruída em `4×` com `caidas/swin2SR-realworld-sr-x4-64-bsrgan-psnr` (`SR`), mantendo o mesmo limiar de detecção (`conf = 0,25`):

| Imagem | Versão | Resolução | Detectado | Conf. YOLO | Área aparente (px) | Proporção (%) | IoU máscara vs. Original |
|---|---|---:|:---:|---:|---:|---:|---:|
| `pluma1.jpg` | Original | 392 × 397 | Sim | 0,8542 | 40.953 | 26,315% | 1,0000 |
| `pluma1.jpg` | Baixa Resolução (LR) | 98 × 99 | Sim | 0,8118 | 2.964 | 30,550% | 0,8474 |
| `pluma1.jpg` | Super-Resolução (SR 4×) | 392 × 396 | Sim | 0,7665 | 46.517 | 29,966% | 0,8721 |
| `pluma2.jpg` | Original | 387 × 382 | Sim | 0,7066 | 45.411 | 30,718% | 1,0000 |
| `pluma2.jpg` | Baixa Resolução (LR) | 97 × 96 | Sim | 0,7303 | 2.759 | 29,628% | 0,9542 |
| `pluma2.jpg` | Super-Resolução (SR 4×) | 388 × 384 | Sim | 0,7134 | 46.416 | 31,153% | 0,9437 |

![Comparação Original vs Baixa Resolução vs Super-Resolução com YOLO e SAM](outputs/figures/comparacao_super_resolucao.png)

![Zoom na região da pluma para inspeção de bordas e artefatos da super-resolução](outputs/figures/zoom_artefatos_super_resolucao.png)


### 3.4 Integração Meteorológica (Copernicus ERA5)

Os dados horários em superfície (`reanalysis-era5-single-levels`, grade `0,25° ≈ 28 km`) foram extraídos para o dia `23/10/2026` (`14:00` a `21:00 UTC` / `11:00` a `18:00 BRT`) e alinhados às coordenadas da Inylbra em **`17:30 UTC` (`14:30 BRT`)**. Convenção adotada: $u_{10} > 0$ para Leste, $v_{10} > 0$ para Norte; direção de transporte indica **para onde** o vento sopra.

| Método de Extração (17:30 UTC) | $u_{10}$ (m/s) | $v_{10}$ (m/s) | Velocidade | Para onde sopra | De onde vem | Temp. 2 m | Umidade Rel. |
|---|---:|---:|---:|---|---|---:|---:|
| Nó mais próximo (`-23,25; -46,00`, 5,55 km, 18:00 UTC) | +2,383 | −1,448 | 2,79 m/s (10,04 km/h) | **121,3° (SE)** | 301,3° (NO) | 21,46 °C | 82,0% |
| Interpolação espaço-temporal linear (17:30 UTC) | +2,546 | −1,787 | 3,11 m/s (11,20 km/h) | **125,1° (SE)** | 305,1° (NO) | 21,01 °C | 83,8% |

Ao longo da tarde, o escoamento permaneceu consistente de **NO para SE** entre `11:00` e `15:00 BRT` (`118,6°–136,5°`), com velocidade máxima às `14:00 BRT` (`3,45 m/s` / `12,40 km/h`), enfraquecendo a partir das `16:00 BRT` (`1,14–1,82 m/s`) e girando gradualmente para Leste/Nordeste.

![Série temporal ERA5, vetor de vento a 10 m e escala da grade sobre Jacareí](outputs/figures/era5_vento_temperatura_inylbra.png)


---

## 4. Respostas às Perguntas de Pesquisa

### Pergunta 1 — O detector identifica a pluma em diferentes condições de iluminação, distância, contraste e fundo?
Na validação controlada sobre o dataset `smoke-2`, o YOLOv8n alcançou `mAP@50 = 0,7211` na época 41 (`Precisão = 0,7256`, `Recall = 0,6737`) e encerrou a época 50 com `Precisão = 0,7791`, `Recall = 0,6483` e `mAP@50-95 = 0,5021`. Em imagens reais independentes do incêndio da Inylbra (`pluma1.jpg` e `pluma2.jpg`), o modelo detectou corretamente a pluma com confiança de `0,8542` e `0,7066`. Contudo, o teste no vídeo bruto revelou uma limitação severa de generalização: barras pretas de *letterboxing* e elementos escuros na cena induziram falsos positivos de alta confiança (`~0,84`). Além disso, como o conjunto independente contém apenas 2 imagens diurnas de alto contraste e não incluiu avaliação formal em cenas noturnas, neblina ou amostras negativas controladas (nuvens sem pluma), não é possível afirmar robustez generalizada para todas as condições de iluminação e fundo.

### Pergunta 2 — A segmentação representa de maneira consistente a forma visível da pluma?
O pipeline YOLO + SAM gerou máscaras coerentes que refletiram a geometria aparente de cada enquadramento: em `pluma1.jpg`, capturou uma pluma mais espalhada horizontalmente (`razão L/A = 1,58`, orientação `−22,79°`, `26,32%` da imagem); em `pluma2.jpg`, capturou a coluna ascendente mais verticalizada (`razão L/A = 0,79`, orientação `+76,08°`, `30,72%` da imagem). Entretanto, em ambas as imagens a caixa delimitadora toca as bordas do quadro (`bbox_x1 = 0,0`, além de `bbox_y1 = 0,1` em `pluma2.jpg`), indicando corte parcial da pluma pelo enquadramento. Como não há anotações manuais de máscara (*ground truth*) para as imagens do evento nem calibração geométrica, a segmentação deve ser interpretada como representação aparente em pixels, sujeita a imprecisões em bordas difusas/semitransparentes.

### Pergunta 3 — Como a área aparente, a orientação e o centroide da pluma variam entre imagens consecutivas?
Na sequência de vídeo bruta (12 quadros a 1 FPS), os atributos permaneceram artificialmente constantes (`área ≈ 931.730–932.076 px`, `centroide ≈ (540,9; 1902,4) px`, `orientação ≈ 0,00°`, `IoU = 0,9991–0,9998`, $|\Delta c_t| \le 0,15\text{ px/s}$) porque o rastreamento acompanhou a barra preta fixa do vídeo, invalidando a medição de escoamento real sem pré-recorte. Já entre `pluma1.jpg` e `pluma2.jpg`, apesar das diferenças numéricas de área (`40.953` vs. `45.411 px`), centroide (`(116,51; 205,92)` vs. `(99,61; 137,94)`) e orientação (`−22,79°` vs. `+76,08°`), **não é metodologicamente válido calcular o deslocamento aparente $\Delta c_t = c_{t+1} - c_t$**, pois são duas imagens de resoluções distintas (`392×397` e `387×382`) e sem garantia de câmera fixa calibrada, confundindo movimento da pluma com mudança de enquadramento.

### Pergunta 4 — A direção de deslocamento observada na imagem é compatível com o vento associado à localização e ao horário?
De acordo com o ERA5 interpolado para `17:30 UTC` (`14:30 BRT`) em Jacareí/SP, o vento a 10 m soprava a `3,11 m/s` (`11,20 km/h`) na direção **Sudeste (`125,1°`)**, ou seja, vindo de Noroeste (`305,1°`), em ambiente a `21,01 °C` e `83,8%` de umidade relativa. Contudo, **não é possível validar ou refutar quantitativamente a compatibilidade direcional** neste estudo porque: (i) o azimute da câmera é desconhecido, impedindo converter esquerda/direita da foto em coordenadas cardeais; (ii) a análise válida utilizou imagens estáticas e não uma sequência temporal de câmera fixa; e (iii) o ERA5 representa vento médio a 10 m em grade de `~28 km`, enquanto uma pluma quente de incêndio industrial ascende por empuxo térmico para níveis superiores e sofre efeitos de relevo e rugosidade urbana.

### Pergunta 5 — A super-resolução melhora a detecção ou a segmentação em imagens de baixa resolução, sem introduzir erros relevantes?
No experimento controlado com `Swin2SR (4×)`, a super-resolução **não trouxe melhoria consistente**:
* **Detecção (YOLO):** a pluma foi detectada em todas as versões, mas a confiança do YOLO caiu após aplicar SR em comparação à própria baixa resolução (`0,8118 → 0,7665` em `pluma1.jpg`; `0,7303 → 0,7134` em `pluma2.jpg`).
* **Segmentação (SAM):** em `pluma1.jpg` houve ganho moderado de fidelidade frente à máscara original (`IoU` subiu de `0,8474` em LR para `0,8721` em SR), mas em `pluma2.jpg` ocorreu leve queda (`0,9542` em LR para `0,9437` em SR), com ampliação da área segmentada (`29,63% → 31,15%`).

Como a fumaça possui bordas naturalmente difusas e já ocupava `~26–31%` da cena mesmo em `~98×98 px`, a reconstrução neural alterou texturas finas sem ganho líquido confiável, indicando que seu uso só se justificaria em cenários extremos de objetos muito pequenos onde o detector falhe em baixa resolução.

---

## 5. Síntese de Limitações e Incertezas

* **Câmera e geometria:** ausência de calibração (distância focal e distância até a fonte desconhecidas), azimute desconhecido, imagens originais de baixa resolução (`~390×390 px`) e truncamento da pluma nas bordas do quadro.
* **Dados de validação e teste:** amostra independente reduzida (2 imagens diurnas de fumaça escura), ausência de máscaras manuais de referência e vulnerabilidade do detector a bordas pretas artificiais (*letterboxing*).
* **Dados meteorológicos (ERA5):** incerteza espacial do evento (`±200 m`) e temporal (`±15 min`); resolução espacial de `0,25° (~28 km)` com nó mais próximo a `5,55 km` da fábrica; diferença física entre vento em superfície (`10 m`) e a altitude efetiva de transporte de uma pluma térmica.
