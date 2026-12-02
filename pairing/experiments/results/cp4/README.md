# CP4 · Mistura de subespaços e atribuição por LID

A **mistura fixa de 5, 10 e 20 features passa a candidata para validação no
CP5**. Cumpriu o critério de desenvolvimento definido antes da experiência.
A regra adaptativa por LID ficou ligeiramente abaixo da mesma mistura com
os tamanhos permutados. O CP4 reutilizou os dados do CP0 e do CP3.
[Protocolo no repositório](../../cp4_protocol.md).

## Resultados nos onze datasets reais

Cada dataset pesa o mesmo na média. A unidade de comparação é o dataset,
depois de agregar os seus três splits e cinco seeds de modelo. AP e ROC-AUC
estão na escala 0–1. Os tempos são médias de segundos de CPU por execução.

| Modelo | AP | ROC-AUC | Treino (s) | Scoring (s) |
|---|---:|---:|---:|---:|
| ADERH original | 0,5407 | **0,8882** | 0,375 | 0,175 |
| Pre-subspace fixo de dez features | 0,5503 | 0,8773 | 0,346 | 0,167 |
| Mistura fixa 5/10/20 | **0,5540** | 0,8816 | 0,344 | 0,167 |
| Mistura atribuída por LID | 0,5531 | 0,8807 | 0,407 | 0,168 |
| Mistura com atribuição permutada | 0,5539 | 0,8808 | 0,407 | 0,166 |

| Contraste de AP | Diferença média | IC bootstrap marginal de 95% | Vitórias / empates / derrotas |
|---|---:|---:|---:|
| Mistura fixa menos pre-subspace | +0,00366 | +0,00109 a +0,00657 | 6 / 3 / 2 |
| LID menos permutada | −0,00084 | −0,00249 a +0,00041 | 4 / 3 / 4 |
| LID menos mistura fixa | −0,00090 | −0,00327 a +0,00126 | 4 / 3 / 4 |
| LID menos pre-subspace | +0,00276 | +0,00035 a +0,00654 | 6 / 3 / 2 |
| Mistura fixa menos ADERH original | +0,01329 | −0,01221 a +0,05274 | 4 / 2 / 5 |

**O que mudou com a mistura.** Face ao pre-subspace, os maiores ganhos de AP
foram em WDBC (+0,0143), Pendigits (+0,0091) e Wine (+0,0082).
As duas perdas foram em Satimage-2 (−0,0014) e WPBC (−0,0001). A vantagem
média persiste quando excluímos WDBC (+0,0026). Tanto a distribuição dos
tamanhos como o número médio de features mudam nesta comparação. Com pelo
menos 20 colunas, a mistura usa 11,64 features por estimador em média.

**O que acrescentou a LID.** A regra atribuiu tamanhos pela mediana de LID
das âncoras nas 165 execuções reais. Compará-la com a permutação preserva os
86/85/85 estimadores de cada tamanho. O delta de AP ficou perto de zero e
o treino com LID demorou cerca de 18% mais do que o da mistura fixa.

**Comparação com o ADERH original.** O ADERH oficial voltou a ser executado nos
mesmos splits que as variantes. A diferença média de AP a favor da mistura
depende do WDBC, onde a AP passou de 0,4402 para 0,6346. Excluindo esse
dataset, o delta sobre o original é −0,0048 nos restantes dez. A ROC-AUC
média do original também é superior à da mistura. O CP4 sustenta testar a
mistura em novos dados. A superioridade geral sobre o ADERH continua em aberto.

Os IC medem a incerteza da média entre datasets. O teste dos sinais avalia
a consistência da direção das diferenças. Todos os valores de p desse teste
após correção de Holm no painel real são 1. [Métricas por dataset](real_summary.csv) ·
[Contrastes e intervalos](real_effects.csv).

## Resultados sintéticos

AP média nas seeds de desenvolvimento 10–29, com duas features informativas.

| Dimensão | Original | Pre-subspace | Mistura fixa | LID | Permutada |
|---:|---:|---:|---:|---:|---:|
| 2 | 0,9881 | 0,9801 | 0,9801 | 0,9801 | 0,9801 |
| 5 | 0,8711 | 0,8538 | 0,8538 | 0,8538 | 0,8538 |
| 10 | 0,7636 | 0,7631 | 0,7657 | 0,7655 | 0,7635 |
| 20 | 0,5674 | 0,5446 | 0,5601 | 0,5637 | 0,5526 |
| 50 | 0,2473 | 0,3019 | 0,2945 | 0,3052 | 0,2821 |
| 100 | 0,0827 | 0,1828 | 0,1755 | 0,1853 | 0,1779 |
| 200 | 0,0503 | 0,1216 | 0,1167 | 0,1158 | 0,1171 |
| 500 | 0,0500 | 0,0902 | 0,0898 | 0,0860 | 0,0877 |

Em 2D e 5D as misturas reproduziram exatamente os scores individuais do
pre-subspace. A mistura fixa recuperou 0,0155 de AP sobre dez features em
20D e ficou ligeiramente abaixo entre 50D e 500D. De 100D a 500D manteve a
vantagem sobre o ADERH original (todos os p dos sinais corrigidos < 0,004).
A 50D a LID superou a permutada em 0,0232 de AP média, com 14 vitórias em
20 seeds e p dos sinais corrigido de 1. O painel real e as restantes
dimensões mostram por que esse resultado isolado é insuficiente para
promover a regra adaptativa. [Métricas sintéticas](synthetic_summary.csv) ·
[Contrastes por dimensão](synthetic_effects.csv).

## Checkpoint e decisão para o CP5

As duas séries partiram do protocolo `4ba72e7`, com cinco processos por
série e um thread numérico por processo. Confirmámos a grelha das 825
avaliações reais e das 800 sintéticas, os 108 contrastes recalculados a
partir dos CSV e a reprodução das 650 linhas de referência dos CP0 e CP3
até 10⁻¹². [Execuções reais](real_runs.csv) · [Execuções sintéticas](synthetic_runs.csv) ·
[Ambiente real](real_metadata.json) · [Ambiente sintético](synthetic_metadata.json).

O CP5 deverá avaliar a mistura cíclica congelada contra o ADERH original e
o pre-subspace de dez features nas seeds 50–69 e em datasets reais adicionais.
A regra de promoção baseou-se na AP do painel de desenvolvimento. O teste
independente permitirá avaliar se um ganho médio desta magnitude se repete.
