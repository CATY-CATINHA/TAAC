# CP4 · Várias dimensões dentro do mesmo ensemble

O CP3 mostrou que WDBC e Waveform favorecem tamanhos diferentes. O CP4 testa se
distribuir os 256 estimadores por três tamanhos melhora a Average Precision (AP)
face ao pre-subspace congelado. Testa também se a geometria das âncoras ajuda a
decidir que tamanho atribuir a cada estimador.

## Modelos e atribuição

| Modelo | Regra definida antes da avaliação |
|---|---|
| `original` | ADERH oficial 1.0.0 |
| `10_shuffled` | Pre-subspace do CP0, até dez features em cada estimador |
| `mix_fixed` | Repetir 5, 10 e 20 pela ordem dos estimadores |
| `mix_lid` | Atribuir 5 às 86 maiores medianas de LID, 10 às 85 seguintes e 20 às 85 menores |
| `mix_permuted` | Permutar entre estimadores o vetor de tamanhos produzido pela regra LID, com um gerador independente da geometria |

Cada mistura tem 86/85/85 estimadores, 18 âncoras por estimador, raios baralhados e
o mesmo peso de 1/256 para cada score. Cada tamanho efetivo é o mínimo entre o
tamanho pedido e o número de colunas. Em dados com pelo menos 20 colunas as
misturas usam, em média, 11,64 features por estimador (2 980 utilizações por
ensemble, contra 2 560 na referência de dez). O controlo permutado permite
comparar a atribuição por LID com o mesmo custo em features. A comparação da
mistura fixa com dez inclui tanto a diversidade de tamanhos como a variação do
número médio de features.

Calculamos a LID no treino normalizado, com o estimador MLE e 20 vizinhos,
excluindo o próprio ponto. Usamos a mediana das LID válidas das 18 âncoras
do estimador, medidas no espaço completo. A hipótese direcional é que vizinhanças
com dimensionalidade intrínseca elevada beneficiem de projeções menores. Um
estimador sem âncoras válidas recebe a mediana global válida para a ordenação.
Desempatamos com uma ordem pseudoaleatória reprodutível. Se o treino tiver até
20 pontos, todas as estimativas forem indefinidas ou a ordenação for constante,
as duas regras usam a mistura cíclica. Até cinco colunas todos os tamanhos
coincidem e dispensamos a LID. A seed de cada estimador identifica as mesmas
âncoras e os mesmos pares nos quatro modelos de subespaço.

## Dados, medição e decisão

Reutilizamos os dados de desenvolvimento do CP0 e CP3. São onze datasets
reais do ADBench, com três splits estratificados 70/30 e cinco seeds por
split, e oito dimensões sintéticas (2 a 500), com 20 seeds (10–29) por dimensão.
O MinMaxScaler é ajustado no treino. Pontuamos o mesmo lote de teste por
split. Verificamos as duas referências face às métricas congeladas do CP0
com tolerância absoluta de 10⁻¹². Até cinco colunas verificamos a igualdade
exata dos scores individuais das misturas com o pre-subspace.

Os contrastes principais são mistura fixa menos dez e LID menos permutada.
Calculamos também LID menos mistura fixa, LID menos dez e cada uma das duas
candidatas menos ADERH oficial. Para cada par reportamos AP e ROC-AUC, diferença
média e mediana, IC bootstrap marginal de 95% da média (20 000 reamostragens),
vitórias, empates, derrotas e teste bilateral dos sinais. A correção de Holm
agrupa os 12 testes reais e, separadamente, os 96 sintéticos. No painel real
cada unidade é a média de um dataset nos 15 pares. No sintético cada seed é
uma unidade dentro da sua dimensão. Registamos cobertura, tempos de CPU de
treino e scoring e medianas das LID das âncoras por orçamento nominal.

A AP do painel real orienta a passagem ao CP5. Para promover a mistura fixa
exigimos que o IC do ganho sobre dez fique acima de zero. Para promover a LID
exigimos também um IC positivo sobre dez, a mistura fixa e o controlo permutado.
Apresentamos a ROC-AUC, o comportamento por dimensão e o custo para interpretar
os compromissos. Se nenhuma regra passar, o pre-subspace continua a candidato
de referência. As seeds 50–69 e os novos datasets reais ficam reservados para
a validação independente no CP5.
