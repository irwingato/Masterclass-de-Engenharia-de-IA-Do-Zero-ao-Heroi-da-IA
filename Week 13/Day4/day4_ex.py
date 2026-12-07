# =============================================================================
# PARTE 1 (COMENTADA): Exemplo com BERT para classificação de sequência
# -----------------------------------------------------------------------------
# Esta seção está comentada e mostra como fazer classificação de sentimento
# usando BERT (modelo bidirecional) com a classe Trainer do Hugging Face.

# from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
# from datasets import load_dataset

# # Carrega o dataset IMDB (avaliações de filmes rotuladas como positiva/negativa)
# dataset = load_dataset("stanfordnlp/imdb")

# # Inicializa o tokenizador BERT base (cased/uncased = sem distinção de maiúsculas)
# tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

# def tokenize_function(examples):
#     # Aplica tokenização: converte texto em IDs de tokens inteiros
#     # truncation=True: corta textos maiores que max_length
#     # padding="max_length": preenche textos curtos até max_length com token de padding
#     # max_length=128: tamanho fixo da sequência (tensor retangular)
#     return tokenizer(examples["text"], truncation=True, padding="max_length", max_length=128)

# tokenized_datasets = dataset.map(tokenize_function, batched=True)

# remove a coluna de texto bruto (não é mais necessária após tokenização)
# tokenized_datasets = tokenized_datasets.remove_columns(["text"])
# renomeia "label" para "labels" (nome esperado pelo Trainer para loss)
# tokenized_datasets = tokenized_datasets.rename_column("label", "labels")
# define formato de retorno como tensores PyTorch
# tokenized_datasets.set_format("torch")

# train_dataset = tokenized_datasets["train"]
# test_dataset = tokenized_datasets["test"]

# Carrega modelo BERT para classificação de sequência com 2 classes (pos/neg)
# model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2)

# training_args = TrainingArguments(
#     output_dir="./results",           # onde salvar checkpoints e logs
#     eval_strategy="epoch",            # avalia ao final de cada época
#     learning_rate=2e-5,               # tamanho do passo de descida do gradiente
#     per_device_train_batch_size=16,   # amostras por GPU/CPU em treino
#     per_device_eval_batch_size=16,    # amostras por GPU/CPU em avaliação
#     num_train_epochs=1,               # número de passadas completas sobre os dados
#     weight_decay=0.01,                # regularização L2 (peso da penalidade sobre pesos)
#     save_total_limit=2                # mantém apenas os 2 melhores checkpoints
# )

# trainer = Trainer(
#     model=model,
#     args=training_args,
#     train_dataset=tokenized_datasets["train"],
#     eval_dataset=tokenized_datasets["test"],
#     processing_class=tokenizer
# )

# trainer.train()                     # executa laço de treino (forward + backward + step)
# results = trainer.evaluate()        # calcula métricas no conjunto de teste
# print("Evaluation Results:", results)

# =============================================================================
# PARTE 2 (ATIVA): Classificação de sentimento com T5 (Text-to-Text Transfer Transformer)
# -----------------------------------------------------------------------------
# O T5 trata TODA tarefa de NLP como "text-to-text": entrada é texto, saída é texto.
# Para sentimento, a entrada é "classify sentiment: <avaliação>" e a saída esperada
# é "positive" ou "negative".

from datasets import load_dataset
from transformers import T5Tokenizer, T5ForConditionalGeneration

# Carrega o dataset IMDB da Hugging Face Datasets (avaliações de filmes + rótulo 0/1)
dataset = load_dataset("stanfordnlp/imdb")

# T5Tokenizer: converte texto em IDs de tokens para o modelo T5
# legacy=False: usa o novo estilo de tokenização (sem tokens especiais antigos do T5)
tokenizer = T5Tokenizer.from_pretrained("t5-small", legacy=False)

# T5ForConditionalGeneration: encoder-decoder treinado para gerar texto dado um texto de entrada
model = T5ForConditionalGeneration.from_pretrained("t5-small")

def preprocess_t5(examples):
    """
    Pré-processa exemplos do IMDB para o formato T5 (text-to-text).
    
    Conceitos de Ciência da Computação:
    - List comprehension: construção eficiente de listas em Python (O(n))
    - Tokenização: mapeamento string -> sequência de inteiros (IDs do vocabulário)
    - Truncation/Padding: garante tensores retangulares para processamento em lote (batch)
    
    Conceitos Matemáticos:
    - Seja x um texto de entrada. O tokenizer calcula a função τ: x -> [t_1, t_2, ..., t_k]
      onde cada t_i ∈ V (vocabulário) é um inteiro.
    - Truncation: se k > max_length, mantém apenas os primeiros max_length tokens.
    - Padding: se k < max_length, adiciona o token de padding (id específico) até atingir max_length.
      Isso resulta em uma matriz M ∈ ℝ^(batch_size × max_length) de IDs inteiros.
    """
    
    # Adiciona prefixo de instrução ao texto: "classify sentiment: <avaliação>"
    # Isso dá ao modelo uma pista sobre qual tarefa executar (multi-task learning via prompt)
    inputs = ["classify sentiment: " + doc for doc in examples["text"]]

    # Tokeniza as entradas (encoder)
    # truncation=True: se exceder 128 tokens, corta
    # padding="max_length": preenche até 128 com token de padding
    model_inputs = tokenizer(inputs, max_length=128, truncation=True, padding="max_length")

    # Converte rótulo numérico (0 ou 1) em texto alvo ("negative" ou "positive")
    # label == 1 -> "positive", caso contrário -> "negative"
    targets = ["positive" if label == 1 else "negative" for label in examples["label"]]

    # Tokeniza os textos alvo (decoder labels)
    # max_length=16 é suficiente para "positive" (8 chars) e "negative" (8 chars)
    labels = tokenizer(targets, max_length=16, truncation=True, padding="max_length")

    # Atribui os IDs tokenizados dos alvos ao campo "labels" do dicionário de entrada
    # O T5 usa esses IDs como targets do decoder durante o treinamento (teacher forcing)
    model_inputs["labels"] = labels["input_ids"]

    return model_inputs

# Aplica a função de pré-processamento a todo o dataset em lotes (batched=True)
# dataset.map: transforma cada exemplo aplicando preprocess_t5, retornando um novo dataset
# com colunas de input_ids, attention_mask e labels (todos como listas de inteiros)
tokenized_t5 = dataset.map(preprocess_t5, batched=True)

# =============================================================================
# RESUMO MATEMÁTICO E DE COMPUTAÇÃO DO T5
# =============================================================================
# 
# 1. ARQUITETURA ENCODER-DECODER (Transformer)
#    - Encoder:  processa a entrada x e produz representações contextuais h_i
#    - Decoder:  gera a saída y token por token, condicionado a h_i e tokens gerados anteriormente
#    - Atenção multi-cabeça: 
#        Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V
#      onde Q, K, V são projeções lineares dos embeddings de entrada.
#    
# 2. TREINAMENTO COM TEACHER FORCING
#    - Durante o treino, o decoder recebe o target deslocado à direita como entrada
#    - A perda é Entropia Cruzada (Cross-Entropy):
#        L = - Σ_t Σ_v y_{t,v} log(p_{t,v})
#      onde y_{t,v} é one-hot do token verdadeiro no passo t, e p_{t,v} é a probabilidade prevista.
#    
# 3. COMPLEXIDADE
#    - Tokenização: O(N * L) onde N = número de exemplos, L = comprimento médio
#    - Memory: O(batch_size * max_length * d_model) para armazenar ativações
#    
# 4. T5 "TEXT-TO-TEXT"
#    - Unifica tarefas (classificação, sumarização, tradução) como seq2seq
#    - Diferente do BERT (apenas encoder, usado para classificação via [CLS])
#    - Diferente do GPT (apenas decoder, autorregRESSivo para geração)
