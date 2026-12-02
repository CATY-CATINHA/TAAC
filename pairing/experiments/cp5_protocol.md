# CP5 · Validação independente da mistura fixa

O CP4 selecionou a mistura cíclica de subespaços pela AP no painel de
desenvolvimento. O CP5 fecha essa experiência. Antes de medir o holdout,
fixamos os três modelos, a lista de dados e a interpretação dos contrastes.

## Comparação e decisão

Usamos o ADERH oficial 1.0.0 (`original`), o pre-subspace congelado de dez
features (`10_shuffled`) e a mistura do commit `4ba72e7` (`mix_fixed`).
Cada ensemble tem 256 estimadores de 18 âncoras. A mistura repete 5, 10 e
20 features ao longo do ensemble (86/85/85), limitadas às colunas
disponíveis, com raios baralhados e pesos iguais. A comparação mede o
efeito conjunto dessa distribuição e da alteração do número médio de features.

A métrica principal é a AP média por dataset no novo painel real. O
ganho incremental do CP4 replica-se se o limite inferior do IC bootstrap
marginal de 95% da diferença **mistura menos dez** for superior a zero.
Usamos o mesmo critério para a comparação **mistura menos original**.
Uma conclusão de melhoria sobre ambas as referências exige passar os dois
critérios. Se um intervalo incluir zero, esse ganho fica por confirmar.
Um intervalo inteiramente negativo indica perda nessa comparação. As
conclusões referem-se ao painel e ao protocolo testados.

## Holdout

- **Sintético.** Usamos pela primeira vez as seeds 50–69 com o gerador
  das duas features informativas, 2 000 pontos e 5% de anomalias. As oito
  dimensões aninhadas são 2, 5, 10, 20, 50, 100, 200 e 500. Dentro de cada
  seed, os pontos e o split estratificado 70/30 são comuns às dimensões.
- **Real.** Fixamos por nome 14 datasets completos do ADBench, distintos dos
  onze do desenvolvimento. Escolhemos dez tarefas tabulares com até 10 000
  linhas e dimensões variadas (annthyroid, fault, glass, Hepatitis, Ionosphere,
  letter, PageBlocks, Pima, speech e vowels) e as quatro tarefas visuais
  ResNet18 mencionadas na Tabela 6 (bottle, leather, toothbrush e MNIST-C
  stripe). A seleção usa a origem, o tamanho e a diversidade dos dados.
  O manifesto fixa os caminhos, hashes SHA-256, dimensões e contagens de
  anomalias. O download usa a revisão ADBench `3dac8221` do CP0.
  [Manifesto CP5](data/cp5_manifest.csv) · [Dados ADBench](https://github.com/Minqi824/ADBench/tree/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets).
- **Comparabilidade com o artigo.** O ficheiro MNIST-C stripe tem os
  10 000 exemplos, 512 features e 500 anomalias indicados no artigo. Nos
  três MVTec, a Tabela 6 indica as mesmas contagens, mas os NPZ públicos
  contêm 292/63, 369/92 e 102/30 exemplos/anomalias, respetivamente.
  Usamos os ficheiros completos nas suas prevalências originais. A
  referência emparelhada é o ADERH oficial executado em cada ficheiro.
  [Tabela 6 do artigo](https://proceedings.neurips.cc/paper_files/paper/2025/file/f2b6bc2104f6f4481eef101f6a32c085-Paper-Conference.pdf).

## Medições e controlos

Em cada dataset real repetimos três splits estratificados 70/30 (RNG 0)
com as cinco seeds de modelo do CP0 (0, 1, 2, 100 e 1000). Os três modelos
partilham split, seed e lote completo de teste. O MinMaxScaler aprende os
limites apenas no treino. O ajuste dos detetores só recebe as features de
treino. As labels servem para estratificar e avaliar.

Calculamos os dois contrastes da candidata e **dez menos original** para
AP e ROC-AUC. Cada dataset real contribui com a média das suas 15 execuções.
Em cada dimensão sintética cada seed contribui com um par. Reportamos
média e mediana dos deltas, IC bootstrap percentil da média (20 000
reamostragens, mesma seed do CP0), vitórias, empates, derrotas e teste
bilateral dos sinais com correção de Holm (seis testes reais e, em família
separada, 48 sintéticos). O teste dos sinais mede a direção das diferenças
entre unidades. Para avaliar o peso das três tarefas MVTec, reportamos
também a diferença média de AP atribuindo à média das três o peso de um
único dataset. É uma análise de sensibilidade descritiva.

Registamos cobertura, tempos de CPU de treino e scoring, revisão do código
e ambiente. Validamos todas as chaves dataset/split/seed/modelo e a igualdade
exata dos scores da mistura e do pre-subspace a 2D e 5D. Os resultados do
CP4 servem de contexto e ficam fora das médias do CP5.
