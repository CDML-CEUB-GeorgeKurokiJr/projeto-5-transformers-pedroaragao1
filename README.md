[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/gIUcegNI)

# NER + BERTimbau — Clusterização de Projetos de P&D

Projeto da disciplina de Deep Learning. Analisa e agrupa projetos de P&D corporativos a partir de títulos e descrições públicas (dataset `georgekurokijr/dl-2024`, Kaggle — 2.725 registros).

A abordagem combina NER personalizado com spaCy, embeddings contextuais do BERTimbau e clusterização KMeans em três versões com ângulos de segmentação distintos.

---

## Notebooks

### V1 — Setor Corporativo (baseline)
`PEDROARAGAO_FINAL_ner-com-bert-v1.ipynb`

Agrupa projetos pelo **setor de negócio do patrocinador**.

- Pré-filtro temático: ~63 termos / 7 categorias
- 7 labels NER: `PETROLEO_GAS_MINERACAO`, `SAUDE_FARMACIA_BIOTEC`, `COSMETICOS_HIGIENE`, `AGRONEGOCIO`, `ALIMENTOS_BEBIDAS`, `ENERGIA_RENOVAVEL`, `AMBIENTAL_SUSTENTABILIDADE`
- 25 épocas · n_init=80 (KMeans) · 3 sets de embeddings
- Representação híbrida: BERT + TF-IDF/SVD + contagens NER + pré-filtro

---

### V2 — Cadeia Produtiva
`PEDROARAGAO_FINAL-ner-com-bert-V2.ipynb`

Agrupa projetos pela **posição na cadeia produtiva** (o que é extraído/transformado/fabricado), não pelo setor do patrocinador.

- Pré-filtro temático: ~56 termos / 7 categorias
- 7 labels NER: `MINERACAO_EXTRATIVISMO`, `QUIMICA_PETROQUIMICA`, `INDUSTRIA_ALIMENTAR_FRIGORIFICO`, `CONSTRUCAO_INFRAESTRUTURA`, `SAUDE_DIAGNOSTICO_EQUIPAMENTOS`, `FLORESTAL_PAPEL_CELULOSE`, `TEXTIL_COURO_VESTUARIO`
- 20 épocas · n_init=30 (KMeans) · 2 sets de embeddings (tempo estimado ~55 min)
- K final: 5 clusters · F1 geral: 0.82

| Cluster | Nome |
|---------|------|
| 0 | Mineração e Extrativismo |
| 1 | Indústria Química e Petroquímica |
| 2 | Processamento de Alimentos e Frigorificação |
| 3 | Construção Civil e Infraestrutura |
| 4 | Saúde Diagnóstica e Equipamentos Médicos |

---

### V3 — Setor Corporativo (refinado)
`PEDROARAGAO_FINAL-ner-com-bert-V3.ipynb`

Mesma estrutura da V1 com correções nas labels NER:

- `ALIMENTOS_BEBIDAS`: termos mais simples e frequentes no corpus
- `AMBIENTAL_SUSTENTABILIDADE`: plurais reais e termos inequívocos
- Gráfico PCA com duas camadas (textos setoriais coloridos / demais em cinza)
- Mapeamento dos clusters ajustado após inspeção TF-IDF + NER

---

## Pipeline (comum às 3 versões)

```
dataset (TSV) → limpeza de ruídos → pré-filtro temático
→ TRAINING_DATA → NER spaCy (pt_core_news_sm)
→ embeddings BERTimbau (neuralmind/bert-base-portuguese-cased)
→ representação híbrida (4 blocos) → KMeans → PCA / t-SNE
```

---

## Como executar (Kaggle)

1. Abra o notebook no Kaggle
2. Em **Add Data**, adicione o dataset `georgekurokijr/dl-2024`
3. Execute todas as células (**Run All**)

Os artefatos gerados (modelo NER, CSVs, PNGs) são salvos em `/kaggle/working/`.

---

## Dependências

```bash
pip install spacy transformers torch scikit-learn pandas matplotlib seaborn
python -m spacy download pt_core_news_sm
```

---

## Comparação entre versões

| | V1 | V2 | V3 |
|---|---|---|---|
| Critério de agrupamento | Setor corporativo | Cadeia produtiva | Setor corporativo (corrigido) |
| Labels NER | 7 setores | 7 segmentos produtivos | 7 setores (ajustados) |
| Sets de embeddings | 3 | 2 | 3 |
| Épocas NER | 25 | 20 | 25 |
| n_init KMeans | 80 | 30 | 80 |

---

**Autor:** Pedro Aragão Dorneles  
**Disciplina:** Deep Learning
