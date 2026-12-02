# CP3 · Dimensão dos subespaços e atribuição dos raios

Este é um checkpoint de desenvolvimento. Usamos as seeds sintéticas 10–29 e o
painel ADBench do CP0. As seeds 50–69 e os futuros datasets de validação
continuam disponíveis para o teste final.

## Comparação

- Cruzar os limites de 5, 10, 20 e todas as features com raios alinhados
  e baralhados. Em cada célula usamos a mesma classe RandomSubspaceADERH,
  os mesmos 256 estimadores, 18 âncoras e a mesma seed. Os raios nascem
  das distâncias entre os parceiros reais dentro do subespaço. O shuffle
  permuta-os dentro do estimador, preservando a sua distribuição.
- Usar o ADERH oficial como nona referência. Cada limite efetivo é o mínimo
  entre o limite pedido e o número de colunas. Células que coincidem usam
  os mesmos resultados dessa execução, incluindo os tempos.
- Reproduzir o desenho do CP0 nas oito dimensões sintéticas e nos onze
  datasets reais completos. Em cada split, ajustar o MinMaxScaler só no
  treino e pontuar o mesmo lote de teste em todos os modelos. Verificar os
  scores agregados do original e do pre-subspace face aos CSV do CP0.

## Medições e interpretação

O contraste principal é AP de 10 features baralhadas menos AP de todas as
features baralhadas. O contraste baralhado menos alinhado para cada dimensão
fixa isola a atribuição dos raios. Calculamos também 5, 10 e 20 menos todas
em ambos os modos e 5 e 20 menos 10 no modo baralhado. Cada contraste usa
pares com a mesma seed e split.

A tabela descritiva inclui AP, ROC-AUC, fração coberta no teste e tempo de CPU
de fit e scoring em segundos (um thread numérico por processo, pré-processamento
e estatística excluídos). Para AP e ROC-AUC aplicamos a estatística do CP0:
delta médio e mediano, IC bootstrap marginal de 95% da média, sinais e Holm.
Cada seed é uma unidade por dimensão sintética. Cada dataset real contribui
uma unidade, com a média dos três splits e cinco seeds. As famílias de Holm
incluem os 12 contrastes × duas métricas no real e também as oito dimensões
no sintético. Resultados por dataset e dimensão permitem verificar se mudar
a escala produz ganhos em sentidos diferentes. Essa é a questão que informa
a decisão de experimentar várias escalas no CP4.
