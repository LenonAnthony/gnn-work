# Próximos passos do grupo

Este arquivo reúne sugestões para Silas e William continuarem o trabalho. A primeira versão já tem o pipeline completo, com o grafo KCRG, os baselines, o MLP, duas GraphSAGE e o controle sem arestas, e os resultados estão no README. Faltam duas frentes que deixam o trabalho mais completo e que podem andar em paralelo. Uma delas treina e compara mais duas arquiteturas de GNN, e a outra monta um site em que dá para ver a busca acontecendo e entender o que o grafo acrescenta. Uma divisão possível é Silas ficar com os modelos e William com o site, mas vocês podem combinar de outro jeito.

**Situação em 1º de dezembro de 2026.** A Frente 1 está feita no PR [#1](https://github.com/LenonAnthony/gnn-work/pull/1), que adiciona a GAT residual e a GCN residual com pesos. Desse trabalho ainda faltam os slides e o envio dos checkpoints novos para o Hugging Face (veja o fim da Frente 1). A Frente 2 continua em aberto.

## Antes de começar

O grafo, as features e os checkpoints não estão no repositório, porque são gerados a partir do PictoInstruct, que só existe na máquina do Lenon. Eles ficam no dataset privado `gnn-group/gnn-work-dados`, no Hugging Face, que só os membros da organização `gnn-group` conseguem baixar. O passo a passo é este.

1. Criem uma conta em https://huggingface.co e mandem o nome de usuário para o Lenon, que faz o convite para a organização `gnn-group` com o papel `read`. O convite chega por e-mail e nas notificações do site, e precisa ser aceito.
2. Gerem um token em https://huggingface.co/settings/tokens com o tipo `Read`, que já dá acesso aos repositórios privados das organizações de que vocês fazem parte. Se preferirem um token `Fine-grained`, é preciso escolher a `gnn-group` na parte de organizações e marcar a leitura dos repositórios, senão o download dá erro 403.
3. Na raiz do repositório, criem um arquivo `.env` com a linha `HF_TOKEN=` seguida do token. Esse arquivo já está no `.gitignore` e não deve ir para o repositório, porque o token dá acesso aos dados.
4. Instalem o ambiente e baixem os arquivos com os dois primeiros comandos abaixo. O download coloca em `data/` o `graph.json`, o `features_labse.npy` e o `features_serafim.npy` (cerca de 86 MB), e em `outputs/` os checkpoints `*_seed3407.pt` (cerca de 25 MB para os quatro da primeira versão; os da GAT e da GCN só vêm depois de enviados, como explicado no fim da Frente 1). O `--include` evita que o `.gitattributes` do Hugging Face venha junto para a raiz do projeto.
5. Confiram se os arquivos vieram inteiros com `sha256sum data/*`. Os hashes do grafo e das duas features precisam ser iguais aos guardados em `data/manifest.json`, na parte `outputs`.
6. Rodem o terceiro comando, que é só um teste rápido de que tudo funciona. Ele grava em `outputs/teste` para não sobrescrever os resultados versionados, e a pasta pode ser apagada depois. A execução completa, com três seeds, leva cerca de 40 minutos em CPU.

```bash
uv sync
uv run --env-file .env hf download gnn-group/gnn-work-dados --repo-type dataset --local-dir . --include "data/*" --include "outputs/*"
uv run python -m gnn.run --seeds 3407 --max-epochs 2 --output outputs/teste
```

Quem treinar um modelo novo e quiser deixar o checkpoint disponível para o outro precisa pedir ao Lenon o papel `write` na organização e usar um token com escrita. O envio usa um comando parecido com o do download, como em `uv run --env-file .env hf upload gnn-group/gnn-work-dados outputs/gat_residual_seed3407.pt outputs/gat_residual_seed3407.pt --type dataset`. O código e os resultados em JSON continuam indo pelo GitHub.

## Frente 1: duas novas GNNs

### O que foi feito

Foram escolhidas a **GAT residual**, que aprende quanto cada vizinho pesa, e a **GCN residual com pesos**, que usa `log1p` dos `edge_weights` que já existem no KCRG. As duas seguem o protocolo da GraphSAGE residual, e a justificativa da escolha, a tabela e as comparações estão no README. Em resumo, a GCN foi escolhida pelo MRR no desenvolvimento por uma margem menor que o desvio entre seeds. As três GNNs residuais empatam no teste, com MRR entre 0,605 e 0,609, e todas superam o controle, o MLP e o Serafim. Todos os modelos foram rodados de novo, e a seed 3407 da GraphSAGE residual variou mais do que a primeira versão registrava, com 0,036 no Hits@10 difícil. Isso está nas Limitações do README.

O código mudou de três jeitos que afetam quem usa os modelos:

- Os modelos são construídos por `build(kind, dim)`, com as chaves `gat_residual` e `gcn_weighted_residual` novas em `TRAINED`.
- O `forward` passou a ser `forward(x, edge_index, edge_weight=None)`.
- `Setup.edges(kind)` devolve `(edge_index, edge_weight)`, então a chamada é `model(setup.x, *setup.edges(kind))`. A GCN precisa dos pesos para dar o resultado certo.

Ainda falta:

- **Slides.** A tabela nova e um slide curto sobre cada arquitetura.
- **Checkpoints.** Enviar `gat_residual_seed3407.pt` e `gcn_weighted_residual_seed3407.pt` para o `gnn-group/gnn-work-dados`, o que exige o papel `write`. Os quatro checkpoints antigos que estão lá são da primeira execução e diferem um pouco do `outputs/results.json` atual. Vale decidir com o Lenon se a execução nova inteira substitui os antigos.
- **Opcional.** A R-GCN ficou de fora e pode entrar depois, assim como mais seeds para separar a GCN da GraphSAGE residual no Hits@10 difícil.

### Plano original

O texto abaixo é o plano que guiou a Frente 1, mantido como referência.

Tudo acontece em `gnn/run.py`. Cada modelo treinado é uma classe cujo `forward(x, edge_index)` devolve embeddings normalizados de dimensão 256, e cada um tem uma chave no dicionário `TRAINED`. Para incluir um modelo novo, basta criar a classe, acrescentar a chave em `TRAINED` e trocar a linha de `train()` que hoje escolhe entre `MLP` e `GraphSAGE` por uma que também construa o modelo novo. A seleção do modelo principal, feita na linha `gnn = max(...)` de `main()`, compara só as duas GraphSAGE e precisa passar a incluir os novos. O resto do protocolo deve ficar igual, ou seja, as mesmas features, a mesma perda InfoNCE com os mesmos negativos e a mesma temperatura, a mesma parada antecipada e as mesmas três seeds. É isso que permite dizer que uma diferença vem da arquitetura.

A GAT (`GATConv` do PyTorch Geometric) é a candidata mais natural, porque troca a média da GraphSAGE por uma atenção que aprende quanto cada vizinho deve pesar. No KCRG isso pode fazer diferença, já que um conceito costuma estar ligado a categorias bem genéricas e a outras bem específicas, e na média todas contam o mesmo. Com quatro cabeças, a dimensão se mantém usando `heads=4` e `concat=False` na última camada.

A segunda pode ser uma R-GCN (`RGCNConv`), que trata cada tipo de aresta com pesos próprios. O tipo sai do tipo dos dois nós nas pontas, que está em `graph["kinds"]`, e o grafo tem cinco tipos.

| Tipo de aresta | Arestas |
| --- | ---: |
| conceito com tag | 25.057 |
| conceito com categoria | 18.081 |
| categoria com tag | 5.247 |
| categoria com categoria | 2.822 |
| tag com tag | 1.928 |

Outra opção, mais simples de implementar, é uma GCN (`GCNConv`) que use os pesos das arestas. O `graph.json` traz em `edge_weights` um peso entre 1 e 591 para cada aresta, e nenhum modelo usa esses pesos hoje, o que aparece como limitação no README. Como os valores são muito desiguais, vale passar `log1p` do peso como `edge_weight`. Qualquer par entre essas três opções serve, desde que o grupo explique por que escolheu.

Na primeira versão, a ligação residual foi o que mais separou as duas GraphSAGE, com MRR de 0,609 contra 0,573. Por isso vale treinar os modelos novos com a mesma ligação residual, somando à saída a projeção `skip` da representação inicial do nó. Sem ela, uma GAT que perca para a GraphSAGE residual pode estar perdendo pela falta do residual, e não pela atenção.

Os números novos entram na tabela do README, com média e desvio de três seeds. A escolha do melhor modelo continua sendo pelo MRR no desenvolvimento, e o teste só é olhado no fim, sem voltar para ajustar hiperparâmetros depois de ver o resultado. A função `compare()` já faz o bootstrap pareado entre dois métodos, e as comparações que interessam são cada modelo novo contra a GraphSAGE residual, contra o controle sem arestas e contra o cosseno Serafim. O README registra que duas execuções em CPU com as mesmas seeds chegaram a variar 0,027 no Hits@10 difícil, então diferenças desse tamanho entre GNNs não devem ser apresentadas como vitória de uma sobre a outra. Os resultados também precisam ir para os slides, numa tabela como a atual e com um slide curto sobre cada arquitetura.

## Frente 2: site para ver a busca

A ideia é que a pessoa digite um conceito e veja, lado a lado, as dez recomendações do cosseno Serafim, do MLP, do controle sem arestas e de uma GNN. A GNN pode ser a GCN residual com pesos, que é a escolhida pelo MRR no desenvolvimento, ou a GraphSAGE residual, já que as duas empatam no teste. Dá também para deixar a pessoa escolher entre as três GNNs residuais. É essa comparação que mostra para que serve o grafo. O Serafim tende a trazer rótulos parecidos na escrita, enquanto a GNN traz itens que dividem categorias e tags com a consulta. Em “tossir”, por exemplo, a GraphSAGE residual põe no top 5 “tossir na cara” e “tossir no lenço”, que são parceiros de synset, e o Serafim não põe nenhum. Como a ARASAAC tem conceitos diferentes com o mesmo nome, a busca precisa mostrar alguma informação junto do rótulo, como a primeira categoria, para a pessoa escolher o conceito certo.

Um backend pequeno em FastAPI resolve. Na inicialização, ele cria o `Setup()` de `gnn/run.py`, constrói cada modelo com `build(kind, dim)`, carrega os checkpoints com `torch.load` e `load_state_dict` e calcula de uma vez os embeddings de todos os nós com `model(setup.x, *setup.edges(kind))`. São 11.865 vetores de 256 dimensões, então cada busca é um produto de matrizes que leva milissegundos em CPU, sem precisar de GPU. Para o Serafim, o score é o produto das features `setup.text["serafim"]`, como em `baselines()`. A função `examples()` de `run.py` já faz essa mesma busca para oito conceitos e serve de ponto de partida.

O que deixa o site interessante é mostrar por que a GNN recomendou cada item. Para cada par entre consulta e recomendação, o backend pode listar as categorias e tags que os dois têm em comum no grafo, a partir de `graph["edges"]` e `graph["kinds"]`. Os nomes das categorias e tags estão em inglês, como vêm da ARASAAC. A tela deve deixar claro que isso é o caminho no grafo que liga os dois conceitos, e não uma explicação de como o modelo decidiu por dentro.

Duas marcações ajudam a ler os resultados. A primeira indica quais recomendações são parceiras de synset, que é a referência silver usada nas métricas e está em `setup.partners`. A segunda mostra em que partição está o conceito buscado, porque os conceitos de otimização foram vistos no treino e tendem a ter resultados melhores que os de teste. Também vale juntar os rótulos idênticos numa linha só, já que hoje eles aparecem repetidos, como “hóquei, hóquei” e “padel, padel” nas recomendações de futebol ou “espirrar” três vezes nas da GAT e da GCN para “tossir”.

Para ficar mais perto de uma prancha de CAA, o site pode mostrar a imagem de cada pictograma. O `graph.json` não guarda o número do pictograma na ARASAAC, mas o arquivo `generation_concepts.jsonl` do PictoInstruct, que o `gnn.data` já lê, tem o campo `pictogram_ids` para cada `concept_id`. O Lenon pode exportar esse mapeamento num arquivo pequeno, e a imagem sai de `https://static.arasaac.org/pictograms/<id>/<id>_300.png`. Os pictogramas são de Sergio Palao para a ARASAAC (Governo de Aragão), sob licença CC BY-NC-SA, e esse crédito precisa aparecer no site.

O visual pode seguir o front do slm-work, que fica na pasta `web/` daquele repositório, para os dois trabalhos ficarem parecidos na apresentação. Com o site pronto, dá ainda para fazer uma avaliação pequena entre vocês, escolhendo uns 30 conceitos de teste e marcando quais recomendações fazem sentido sem saber qual modelo gerou cada lista. Isso enriquece a discussão, mas não substitui uma avaliação com profissionais de CAA e deve ser apresentado assim.

## Cuidados

Compartilhar um synset é um sinal aproximado de proximidade, e não um julgamento profissional sobre quais pictogramas devem aparecer juntos. Por isso, nem os modelos novos nem o site devem ser apresentados como validados para uso em CAA. O grafo também é usado de forma transdutiva, com os conceitos de teste participando da passagem de mensagens, e isso vale igualmente para as arquiteturas novas.

Cada frente pode ficar numa branch própria, com pull request para a `main`. A pasta `data/`, os checkpoints e os caches já estão no `.gitignore` e não devem entrar no repositório. As mensagens de commit seguem o padrão convencional numa linha só, como `feat: adiciona GAT residual à comparação`.
