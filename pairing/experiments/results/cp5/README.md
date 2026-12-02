# CP5 · Validação independente dos subespaços

**O pequeno ganho da mistura observado no CP4 não se repetiu nos novos dados
reais.** A diferença de AP média face ao pre-subspace passou de +0,00366 no
desenvolvimento para −0,00258 na validação. A vantagem dos subespaços sobre
o ADERH original confirmou-se no sintético de alta dimensão. Encerramos
esta etapa com o **pre-subspace de dez features como variante de referência**.
[Protocolo congelado](../../cp5_protocol.md) · [Resultado de desenvolvimento](../cp4/README.md).

## Resultados nos 14 novos datasets reais

Cada dataset pesa o mesmo depois de calcular a média dos três splits e cinco
seeds de cada modelo. AP e ROC-AUC estão na escala 0–1. Os tempos são médias
em segundos de CPU por execução, medidas neste equipamento.

| Modelo | AP | ROC-AUC | Cobertura | Treino (s) | Scoring (s) |
|---|---:|---:|---:|---:|---:|
| ADERH original | 0,5213 | **0,8220** | 98,15% | 0,542 | 0,241 |
| Pre-subspace de dez features | **0,5261** | 0,8188 | 99,99% | 0,305 | 0,151 |
| Mistura fixa 5/10/20 | 0,5236 | 0,8183 | 99,9975% | 0,308 | 0,154 |

| Contraste de AP | Diferença média | IC bootstrap marginal de 95% | Vitórias / empates / derrotas |
|---|---:|---:|---:|
| Mistura menos pre-subspace | −0,00258 | −0,00572 a +0,00003 | 6 / 0 / 8 |
| Mistura menos original | +0,00221 | −0,01205 a +0,01662 | 8 / 0 / 6 |
| Pre-subspace menos original | +0,00479 | −0,00759 a +0,01772 | 8 / 0 / 6 |

Os dois contrastes da candidata ficaram aquém do critério pré-definido,
que exigia um limite inferior acima de zero. O pre-subspace teve a maior
AP média e o original teve a maior ROC-AUC média. Os intervalos entre
modelos incluem zero também em ROC-AUC. Todos os p dos testes dos sinais
após correção de Holm no painel real são 1.

O efeito varia com o dataset. Face ao original, a mistura ganhou cerca de
0,054 de AP em MVTec leather e perdeu cerca de 0,056 em vowels. Face ao
pre-subspace, as maiores perdas ocorreram em vowels (−0,0171) e PageBlocks
(−0,0114). Ao dar à média das três tarefas MVTec o peso de um único dataset,
o delta da mistura é −0,00286 sobre dez e +0,00056 sobre o original.
[Métricas por dataset](real_summary.csv) · [Contrastes e intervalos](real_effects.csv).

### Comparação com os dados do artigo

O painel inclui dez datasets tabulares e quatro tarefas visuais ResNet18
da Tabela 6. Em MNIST-C stripe, a AP e a ROC-AUC do original reexecutado
foram 0,6603 e 0,9845. O artigo reporta AUC-PR de 0,699 e ROC-AUC de 0,986.
A mistura atingiu AP de 0,7002 e ROC-AUC de 0,9837 no nosso protocolo.
A comparação emparelhada usa a mesma normalização de treino, splits e lotes
de teste para os três modelos. Os ficheiros públicos MVTec têm contagens
diferentes das indicadas na Tabela 6. Os respetivos resultados descrevem
as versões identificadas no manifesto. [Tabelas 1, 6 e 8 do artigo](https://proceedings.neurips.cc/paper_files/paper/2025/file/f2b6bc2104f6f4481eef101f6a32c085-Paper-Conference.pdf) · [Manifesto CP5](../../data/cp5_manifest.csv).

## Resultados sintéticos nas seeds 50–69

AP média dos três modelos nas 20 seeds reservadas. Cada linha acrescenta
features de ruído aos mesmos pontos e às mesmas duas features informativas.

| Dimensão | ADERH original | Pre-subspace de dez | Mistura fixa |
|---:|---:|---:|---:|
| 2 | 0,9829 | 0,9738 | 0,9738 |
| 5 | 0,8946 | 0,8773 | 0,8773 |
| 10 | 0,7502 | 0,7425 | 0,7447 |
| 20 | 0,5622 | 0,5527 | 0,5475 |
| 50 | 0,2633 | 0,2907 | 0,3038 |
| 100 | 0,0840 | 0,1913 | 0,1817 |
| 200 | 0,0503 | 0,1301 | 0,1271 |
| 500 | 0,0500 | 0,1107 | 0,1029 |

Em 100D, 200D e 500D, a mistura ganhou ao original em AP em todas as 20
seeds de cada dimensão (p dos sinais após Holm < 0,001 nas três). O original
cobriu, respetivamente, 59,6%, 0,7% e 0% dos pontos de teste. Os dois modelos
com subespaços cobriram 100% nos três casos. Em 500D o original atribuiu
o mesmo score a todos os pontos e a AP coincidiu com a prevalência de 5%.
Com dez features, a AP média foi ligeiramente superior à da mistura nas
três dimensões. O IC do delta entre as duas variantes de subespaço inclui
zero em todas as dimensões. [Métricas por dimensão](synthetic_summary.csv) ·
[Contrastes sintéticos](synthetic_effects.csv).

## Verificação do checkpoint

As duas séries arrancaram do commit `71a411a` com a árvore de trabalho limpa
e as três configurações congeladas. Validámos as 630 avaliações reais e as
480 sintéticas, incluindo os 86/85/85 estimadores da mistura em cada
execução. Recalculámos os resumos e os 54 contrastes a partir dos CSV. Uma
segunda execução do dataset glass e da seed sintética 69 reproduziu a AP,
a ROC-AUC e a fração sem cobertura das 69 linhas, com tolerância absoluta
de 10⁻¹². [Execuções reais](real_runs.csv) · [Execuções sintéticas](synthetic_runs.csv) ·
[Ambiente real](real_metadata.json) · [Ambiente sintético](synthetic_metadata.json).
