# gnn-work

**Recomendação de Pictogramas utilizando uma rede neural GNN**

Grupo 2: Lenon Anthony de Souza da Silva, Silas Augusto Ramos dos Santos e William Kauã Soares da Silva.

Dado um conceito de pictograma da ARASAAC, o sistema recomenda os conceitos mais próximos a ele. A recomendação usa o grafo KCRG construído no PictoInstruct, em que cada conceito se liga às categorias e tags que a ARASAAC atribui aos seus pictogramas. Uma GNN aprende embeddings dos nós a partir do texto do rótulo e da vizinhança no grafo, e os conceitos recomendados são os vizinhos mais próximos nesse espaço. Comparamos três arquiteturas de GNN (GraphSAGE, GAT e GCN com pesos nas arestas) sob o mesmo protocolo de treino.

## Dados

O grafo vem do PictoInstruct (`data/processed/offline/graphs/G_kcrg.json`) e é lido sem alterações.

| Medida | Valor |
| --- | ---: |
| nós | 11.865 |
| conceitos (âncoras) | 10.772 |
| categorias | 567 |
| tags | 526 |
| arestas | 53.135 |

O KCRG não tem arestas diretas entre conceitos. Dois conceitos só se encontram por meio de uma categoria ou tag em comum. Para saber se uma recomendação acertou, usamos uma relação que fica fora do grafo, a dos synsets do WordNet anotados na ARASAAC. Dois conceitos formam um par positivo quando compartilham pelo menos um synset, como “tossir” e “tossir no lenço” ou “planta” e “seres vivos”. Os quatro synsets com mais de 50 conceitos ficam de fora, porque juntam todos os números e todas as lojas. Restam 15.719 pares envolvendo 6.295 conceitos. Em 9.518 desses pares os rótulos não têm nenhuma palavra em comum, e eles formam o subconjunto difícil da avaliação. Os synsets grandes pesam nesse subconjunto, porque 2.091 desses pares vêm de synsets com 20 conceitos ou mais, como letras, províncias espanholas e horas do relógio. Em outros 1.206 pares os dois rótulos são idênticos, já que a ARASAAC tem conceitos diferentes com o mesmo nome.

A partição em otimização, desenvolvimento e teste é a mesma do dataset offline silver do PictoInstruct. O treino usa só os pares em que os dois conceitos estão na otimização. Os conceitos de desenvolvimento e de teste entram como consultas, e todos os 10.772 conceitos concorrem como candidatos.

## Modelos

Cada nó recebe como feature o embedding do rótulo no LaBSE e no Serafim, mais o tipo do nó.

| Modelo | Usa texto | Usa grafo | Treinado |
| --- | :-: | :-: | :-: |
| Aleatório | | | |
| Popularidade (grau no KCRG) | | ✓ | |
| Adamic-Adar (dois saltos no KCRG) | | ✓ | |
| Cosseno LaBSE | ✓ | | |
| Cosseno Serafim | ✓ | | |
| MLP | ✓ | | ✓ |
| GraphSAGE residual sem arestas (controle) | ✓ | | ✓ |
| GraphSAGE | ✓ | ✓ | ✓ |
| GraphSAGE residual | ✓ | ✓ | ✓ |
| GAT residual | ✓ | ✓ | ✓ |
| GCN residual com pesos | ✓ | ✓ (com pesos) | ✓ |

Os modelos treinados usam as mesmas features, o mesmo tamanho de embedding (256) e a mesma perda contrastiva InfoNCE. A perda usa os outros pares do lote e mais 1.024 conceitos sorteados como negativos, com temperatura de 0,05. A GraphSAGE tem duas camadas com agregação por média. A variante residual soma à saída uma projeção da representação do próprio nó antes da passagem de mensagens. Como o MLP e a GraphSAGE diferem também na arquitetura, o controle é a GraphSAGE residual treinada e avaliada sem nenhuma aresta. Com agregação por média, um nó sem vizinhos recebe zero da passagem de mensagens, então o controle tem a mesma arquitetura e o mesmo número de parâmetros da residual, mas não usa o grafo. A comparação entre a residual e o controle é a mais direta para o efeito do grafo.

As duas arquiteturas novas mudam só a forma de agregar os vizinhos e mantêm o resto da GraphSAGE residual: a mesma projeção de entrada, duas camadas, a mesma ligação residual, o mesmo dropout e o mesmo treino. A residual entra nas duas porque foi ela que mais separou as duas GraphSAGE, e sem ela não daria para saber se uma diferença vem da agregação ou da falta do residual.

- **GAT residual** (`GATConv`). Troca a média por uma atenção que aprende quanto cada vizinho pesa. No KCRG um conceito costuma estar ligado tanto a categorias genéricas quanto a tags bem específicas, e na média todas contam igual. A primeira camada tem quatro cabeças de 128 dimensões concatenadas (512), e a segunda tem quatro cabeças de 256 dimensões cuja média dá a saída (`concat=False`).
- **GCN residual com pesos** (`GCNConv`). Usa os pesos das arestas do KCRG, que vão de 1 a 591 e que nenhum modelo usava antes. Como os valores são muito desiguais (mediana 1, percentil 99 igual a 32), cada aresta entra com `log1p` do peso, e a GCN faz a normalização simétrica pelo grau ponderado.

A GAT testa se aprender o peso de cada vizinho ajuda, e a GCN testa se os pesos que já existem no grafo ajudam. A R-GCN, que separa os cinco tipos de aresta, ficou de fora para manter a comparação em duas perguntas. A GAT e a GCN acrescentam laços próprios em cada nó, enquanto a GraphSAGE trata o próprio nó por um peso separado. A GAT custa cerca de três vezes mais tempo de treino em CPU (cerca de 5 minutos por seed, contra 1,5 a 2 minutos das outras).

A variante principal é escolhida pelo MRR no desenvolvimento. O treino usa AdamW com lr de 1e-3 e para cedo pelo MRR no desenvolvimento, com paciência de 20 épocas. Cada modelo é treinado com três seeds. Os hiperparâmetros foram fixados antes do treino e não passaram por busca.

## Métricas

- Recall@5, Recall@10, NDCG@10 e MRR, calculados por consulta.
- Hits@10 e MRR por par no modo filtrado, em que os outros positivos da consulta saem da frente. Os pares são contados por consulta, então um par entre dois conceitos de teste entra duas vezes, uma em cada sentido.
- As duas métricas por par também são calculadas no subconjunto difícil e, para reduzir o peso dos synsets grandes, nos pares difíceis cujo menor synset em comum tem menos de 20 conceitos.
- Intervalos de confiança de 95% por bootstrap pareado sobre as consultas de teste, com 10.000 iterações. No Hits@10 por par, cada consulta reamostrada pesa pelo número de pares que tem.
- Empates de score são resolvidos por uma permutação fixa.

## Como rodar

```bash
uv sync
uv run python -m gnn.data   # monta data/graph.json e as features (CPU)
uv run python -m gnn.run    # baselines, MLP, controle, GraphSAGE, GAT e GCN; grava outputs/ (cerca de 40 min em CPU)
```

Tudo roda em CPU. O `gnn.data` lê o PictoInstruct, cujo caminho pode ser trocado pela variável `PICTOINSTRUCT_ROOT`, e baixa os encoders nas revisões fixadas em `gnn/data.py`. O grafo, as features e os checkpoints não estão no repositório. Os membros do grupo baixam esses arquivos do dataset privado `gnn-group/gnn-work-dados`, no Hugging Face, como descrito em `PROXIMOS_PASSOS.md`. O `data/manifest.json` guarda os hashes das fontes e dos arquivos gerados, e `outputs/results.json`, `outputs/examples.json` e `outputs/training_log.json` estão versionados.

## Resultados

Teste com 1.327 consultas e 10.772 candidatos. Nos modelos treinados, média e desvio padrão de três seeds. As duas últimas colunas são o Hits@10 por par, filtrado, nos 5.365 pares de teste sem palavra em comum e nos 3.563 desses pares cujo menor synset tem menos de 20 conceitos.

| Método | Recall@10 | NDCG@10 | MRR | Hits@10 difícil | Hits@10 difícil, synset < 20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Aleatório | 0,000 | 0,000 | 0,002 | 0,000 | 0,000 |
| Popularidade | 0,002 | 0,001 | 0,004 | 0,002 | 0,003 |
| Adamic-Adar | 0,251 | 0,213 | 0,290 | 0,209 | 0,218 |
| Cosseno LaBSE | 0,430 | 0,422 | 0,547 | 0,199 | 0,198 |
| Cosseno Serafim | 0,482 | 0,451 | 0,568 | 0,165 | 0,231 |
| MLP | 0,464 ± 0,012 | 0,451 ± 0,006 | 0,568 ± 0,003 | 0,227 ± 0,016 | 0,260 ± 0,019 |
| Controle sem arestas | 0,465 ± 0,008 | 0,450 ± 0,002 | 0,562 ± 0,002 | 0,232 ± 0,007 | 0,265 ± 0,004 |
| GraphSAGE | 0,450 ± 0,007 | 0,449 ± 0,004 | 0,573 ± 0,002 | 0,308 ± 0,007 | 0,293 ± 0,004 |
| GraphSAGE residual | 0,487 ± 0,012 | 0,484 ± 0,009 | 0,605 ± 0,007 | 0,305 ± 0,026 | 0,304 ± 0,021 |
| GAT residual | 0,491 ± 0,001 | 0,489 ± 0,001 | 0,608 ± 0,000 | 0,301 ± 0,005 | 0,310 ± 0,010 |
| GCN residual com pesos | 0,494 ± 0,006 | 0,493 ± 0,005 | 0,609 ± 0,004 | 0,336 ± 0,013 | 0,304 ± 0,016 |

Todos os modelos treinados foram rodados de novo junto com a GAT e a GCN, na mesma máquina e com as mesmas seeds, para que a tabela inteira venha de uma única execução. Os baselines não mudam, e nas médias de MRR o MLP, o controle e a GraphSAGE simples ficaram a até 0,003 da primeira versão. A maior mudança foi na seed 3407 da GraphSAGE residual, que caiu de 0,615 para 0,598 no MRR e de 0,312 para 0,276 no Hits@10 difícil, com o mesmo código e os mesmos dados (ver Limitações).

### Escolha do modelo

A GCN residual com pesos foi escolhida pelo MRR no desenvolvimento, com 0,616, mas por muito pouco. A GAT residual teve 0,614 e a GraphSAGE residual 0,613, diferenças menores que o desvio entre seeds de cada uma (0,004 a 0,005). A GraphSAGE simples teve 0,574. No teste, as três GNNs residuais também ficam empatadas no MRR (0,605 a 0,609) e no Recall@10 (0,487 a 0,494). Na prática, as três são equivalentes nas métricas por consulta, e a escolha da GCN não deve ser lida como vitória dela.

No bootstrap pareado da seed 3407, a GCN supera no MRR o controle sem arestas por 0,053 (IC 95% de 0,039 a 0,067), o MLP por 0,048 (de 0,035 a 0,062) e o cosseno Serafim por 0,045 (de 0,029 a 0,062). No Recall@10, a diferença para o Serafim é de 0,017 (de 0,003 a 0,031). A GAT supera o controle por 0,048 no MRR (de 0,034 a 0,061) e o Serafim por 0,040 (de 0,023 a 0,057), mas no Recall@10 a diferença para o Serafim inclui o zero (0,009, de −0,006 a 0,024). O controle e o MLP ficam empatados (−0,005 no MRR, de −0,015 a 0,006), então a arquitetura sem as arestas não explica o ganho das GNNs.

### Pares sem palavra em comum

Nos pares difíceis, a GCN acerta no top 10 33,6% dos pares, contra 30,5% da GraphSAGE residual, 30,1% da GAT, 23,2% do controle, 22,7% do MLP e 16,5% do Serafim. A diferença da GCN para o controle é de 0,105 (de 0,080 a 0,131) e para o Serafim é de 0,180 (de 0,150 a 0,210). Quando o subconjunto se limita aos synsets com menos de 20 conceitos, as três residuais voltam a empatar (0,304 a 0,310). A vantagem sobre o controle continua acima de zero (0,045 para a GCN, de 0,032 a 0,060, e 0,053 para a GAT, de 0,038 a 0,068), assim como a vantagem sobre o Serafim (0,083 para a GCN, de 0,061 a 0,105, e 0,090 para a GAT, de 0,067 a 0,114). Ou seja, a vantagem da GCN no subconjunto difícil se concentra nos synsets grandes, como letras, províncias espanholas e horas do relógio.

### GCN e GAT contra a GraphSAGE residual

O bootstrap da seed 3407 dá à GCN vantagem sobre a GraphSAGE residual no MRR (0,015, de 0,003 a 0,028) e no Hits@10 difícil (0,069, de 0,049 a 0,089), e dá à GAT vantagem no Hits@10 difícil restrito a synsets pequenos (0,041, de 0,026 a 0,056). Esses intervalos não devem ser lidos como vitória, porque só medem a variação entre consultas. A seed 3407 da GraphSAGE residual foi a pior das três nesta execução, e a mesma seed deu 0,615 de MRR e 0,312 de Hits@10 difícil na primeira versão. Nas médias de três seeds, a GCN fica 0,004 acima da GraphSAGE residual no MRR e 0,031 acima no Hits@10 difícil, e a GAT fica 0,003 acima no MRR e 0,004 abaixo no Hits@10 difícil. São diferenças do tamanho da variação entre execuções em CPU. A conclusão que os dados sustentam é que nem a atenção nem os pesos das arestas mudam o resultado de forma clara em relação à média, desde que haja a ligação residual, que levou as três arquiteturas para perto de 0,61 de MRR, contra 0,573 da GraphSAGE simples. A GAT se destaca pela estabilidade, com desvio quase nulo entre seeds no MRR e no Recall@10, e a GCN tem a maior média no Hits@10 difícil, o que vale testar com mais seeds.

Os números completos estão em `outputs/results.json` e os exemplos de recomendação em `outputs/examples.json`.

## Limitações

Compartilhar um synset é um sinal silver de proximidade, e não um julgamento profissional de CAA sobre quais pictogramas devem aparecer juntos numa prancha. Parte dos pares é composicional, como “escovar” e “escovar os dentes”, e 1.206 pares têm rótulos idênticos, o que favorece os modelos de texto e também faz rótulos repetidos aparecerem juntos nas listas de recomendação. O grafo é usado de forma transdutiva, já que os conceitos de teste participam da passagem de mensagens com suas categorias e tags. Isso equivale a supor que um pictograma novo já chega com os metadados da ARASAAC, mas sem anotação de synset. Os negativos sorteados no treino vêm de todos os conceitos, inclusive os de desenvolvimento e de teste, e podem incluir parceiros verdadeiros de synset, que a InfoNCE trata como negativos. Só a GCN usa os pesos das arestas do KCRG, como `log1p` do peso. Os outros modelos e o Adamic-Adar tratam todas as arestas igualmente, e nenhum modelo distingue os cinco tipos de aresta.

Os intervalos de confiança vêm de uma única seed e de uma única partição. Duas execuções com as mesmas seeds em CPU não deram números idênticos. Na primeira versão, a maior diferença foi de 0,027 no Hits@10 difícil de uma seed da GraphSAGE simples. Na execução que incluiu a GAT e a GCN, a seed 3407 da GraphSAGE residual variou 0,017 no MRR e 0,036 no Hits@10 difícil em relação à primeira versão. Essa variação é do tamanho das diferenças entre as três GNNs residuais, e por isso nenhuma delas é apresentada como melhor que as outras. Ela também mudou os intervalos da GraphSAGE residual contra o controle, que eram de 0,061 no MRR na primeira versão e agora são de 0,037 (de 0,023 a 0,052), sempre com a mesma seed. As diferenças das GNNs residuais para o controle, o MLP e os baselines de texto ficam acima dessa variação nas duas execuções.
