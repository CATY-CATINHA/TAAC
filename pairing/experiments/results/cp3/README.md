# CP3 · Quanto do ganho vem do subespaço e quanto vem dos raios?

O CP3 mede os dois efeitos no mesmo conjunto de dados do CP0. As oito
células variam o número de features e a atribuição dos raios. O ADERH
oficial constitui a nona referência. As duas séries começaram no commit
`e2cacc2`, com cinco processos por série e um thread numérico por processo.
As tabelas reportam Average Precision (AP) na escala 0–1.
[Protocolo congelado](../../cp3_protocol.md) · [Execução](../../README.md#cp3--feature-budgets-and-radius-reassignment).

## Sintético com duas features informativas

Cada valor é a média das 20 seeds 10–29. Na tabela, «todas» usa o mesmo
algoritmo de construção de pares que as três variantes por subespaço.
B indica raios baralhados e A indica raios alinhados.

| Dimensão | 5 (B) | 10 (B) | 20 (B) | Todas (B) | Todas (A) | ADERH original |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0,9801 | 0,9801 | 0,9801 | 0,9801 | 0,7282 | 0,9881 |
| 5 | 0,8538 | 0,8538 | 0,8538 | 0,8538 | 0,6381 | 0,8711 |
| 10 | 0,7669 | 0,7631 | 0,7631 | 0,7631 | 0,5784 | 0,7636 |
| 20 | 0,5439 | 0,5446 | 0,5719 | 0,5719 | 0,4418 | 0,5674 |
| 50 | 0,2826 | 0,3019 | 0,2979 | 0,2653 | 0,1466 | 0,2473 |
| 100 | 0,1751 | 0,1828 | 0,1809 | 0,0842 | 0,0572 | 0,0827 |
| 200 | 0,1197 | 0,1216 | 0,1235 | 0,0502 | 0,0500 | 0,0503 |
| 500 | 0,0957 | 0,0902 | 0,0844 | 0,0500 | 0,0500 | 0,0500 |

O efeito depende do regime. Em 2D o orçamento de features é idêntico em
todas as células. Só baralhar os raios aumenta a AP de 0,7282 para 0,9801.
Em 100D, mantendo os raios baralhados, passar de todas para dez features
aumenta a AP em 0,0987 (IC 95% de 0,0709 a 0,1253, 19 vitórias em 20,
p de Holm = 0,0053). Mantendo dez features, baralhar os raios acrescenta
0,0117 em média. Em 200D e 500D o contraste principal é +0,0713 e +0,0402,
respetivamente, com 20 vitórias em 20 nas duas dimensões. A 20D, o mesmo
contraste é −0,0273.

Em 500D todas as features com raios baralhados cobrem 0% dos pontos de
teste; com dez features, a cobertura chega a 100%. O custo médio de CPU de
treino / scoring por execução foi 1,159 / 0,403 s com todas as features
e 0,296 / 0,148 s com dez. As medições de CPU incluem a implementação de
cada modelo e variam com o equipamento e a carga.
[Métricas das nove configurações](synthetic_summary.csv) · [Contrastes emparelhados](synthetic_effects.csv).

## Painel real

Cada dataset contribui com o mesmo peso e com a média das suas 15 execuções.
A cobertura é a fração de pontos de teste cobertos pelo ensemble.

| Features | Raios | AP | ROC-AUC | Cobertura (%) | Treino (s CPU) | Scoring (s CPU) |
|---|---|---:|---:|---:|---:|---:|
| 5 | Alinhados | 0,5344 | 0,8680 | 100,00 | 0,341 | 0,164 |
| 5 | Baralhados | 0,5501 | 0,8764 | 100,00 | 0,342 | 0,164 |
| 10 | Alinhados | 0,5273 | 0,8666 | 100,00 | 0,347 | 0,166 |
| 10 | Baralhados | 0,5503 | 0,8773 | 100,00 | 0,346 | 0,166 |
| 20 | Alinhados | 0,5091 | 0,8662 | 100,00 | 0,355 | 0,167 |
| 20 | Baralhados | 0,5401 | 0,8820 | 100,00 | 0,353 | 0,167 |
| Todas | Alinhados | 0,5084 | 0,8728 | 99,96 | 0,401 | 0,183 |
| Todas | Baralhados | 0,5377 | 0,8860 | 99,99 | 0,399 | 0,184 |
| Todas | ADERH oficial | 0,5407 | 0,8882 | 99,99 | 0,372 | 0,174 |

Com raios baralhados, passar de todas para dez features aumenta a AP
média em 0,0126 (IC 95% de −0,0132 a +0,0547) e reduz a ROC-AUC em
0,0087. Em AP há duas vitórias, três empates e seis derrotas. No WDBC,
essa mudança aumenta a AP de 0,4106 para 0,6203. Como diagnóstico de
sensibilidade, retirando o WDBC, o delta médio dos restantes dez é −0,0072.
O WDBC tem apenas três anomalias por split de teste.

Com dez features, a reassociação dos raios acrescenta 0,0230 à AP média
(IC 95% de −0,0012 a +0,0491). As diferenças de AP entre cinco e dez
features com raios baralhados quase se anulam na média (−0,00025). Os
intervalos são marginais e quantificam o efeito médio. No teste de
consistência da direção, todos os 24 valores de p corrigidos por Holm no
painel real são 1. [Resultados por dataset](real_summary.csv) · [Efeitos globais](real_effects.csv).

## Decisão para o CP4

Manter **10 features com raios baralhados** como referência congelada. Há
motivo para testar um ensemble de várias escalas. Com raios baralhados, o
WDBC favorece 5 face a 20 features (AP 0,6672 contra 0,4504), enquanto
Waveform favorece 20 face a 5 (0,1336 contra 0,0745) e Cardio também
(0,5459 contra 0,5079). Em cada um dos três datasets a direção repete-se
nos três splits, que partilham observações.

A experiência seguinte proposta é combinar 5, 10 e 20 features num único
ensemble de 256 estimadores e compará-lo com o pre-subspace fixo. Uma
atribuição por LID poderá depois ser comparada com uma permutação dos mesmos
tamanhos entre estimadores. Estes resultados de desenvolvimento justificam
a comparação; o eventual ganho da mistura exige medição direta.

## Verificação do checkpoint

Os CSV contêm 1 440 avaliações sintéticas e 1 485 reais. Limites que
coincidem no mesmo split reutilizam a mesma execução. A coluna
`timed_model` identifica a medição de origem. São 1 080 e 1 335 ajustes
distintos, respetivamente. As 650 linhas de referência (original e
pre-subspace) reproduzem AP, ROC-AUC e fração sem cobertura do CP0 com
tolerância absoluta de 10⁻¹². Os resumos e os 216 contrastes foram
recalculados a partir dos CSV brutos. [Execuções reais](real_runs.csv) ·
[Execuções sintéticas](synthetic_runs.csv) · [Ambiente real](real_metadata.json) ·
[Ambiente sintético](synthetic_metadata.json).
