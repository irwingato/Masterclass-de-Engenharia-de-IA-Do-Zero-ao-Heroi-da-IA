# day6_ex.py - Fine-tuning do BioBERT para classificação de abstracts de RCT (PubMed 20k)
# Este script carrega um dataset de abstracts médicos, tokeniza com o tokenizer do BioBERT,
# faz fine-tuning de um modelo de sequência para classificação com 5 classes e, ao final,
# aplica uma simples augmentação de texto por substituição de sinônimos.

import random
import re
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer

# ============================================================================
# 1. CARREGAMENTO DO DATASET
# ============================================================================
# O Hugging Face Hub disponibiliza datasets prontos para uso em NLP.
# load_dataset baixa (ou usa cache local) o dataset "pubmed_rct" na versão "20k_rct",
# que contém cerca de 20 mil abstracts de ensaios clínicos randomizados (RCTs),
# divididos em splits: train, validation e test.
#
# trust_remote_code=True permite executar scripts de processamento personalizado
# do autor do dataset no Hub (necessário para alguns datasets).
#
# dataset é um DatasetDict (dicionário de objetos Dataset), otimizado colunarmente
# (semelhante a Apache Arrow), o que torna acesso a colunas muito rápido.
dataset = load_dataset("pubmed_rct", "20k_rct", trust_remote_code=True)

# Imprime o primeiro exemplo do treino para inspecionar colunas (ex: 'text' e 'label').
# Saída típica: {'text': 'METHODS: ... RESULTS: ...', 'label': 2}
print(dataset["train"][0])

# ============================================================================
# 2. TOKENIZER E MODELO (BIOBERT)
# ============================================================================
# Modelo pré-treinado em corpus biomédico (PubMed). Usamos o mesmo nome para tokenizer
# e modelo para garantir compatibilidade de vocabulário (cased).
MODEL_NAME = "dmis-lab/biobert-base-cased-v1.1"

# AutoTokenizer carrega o tokenizer adequado automaticamente com base no nome do modelo.
# O BioBERT utiliza WordPiece tokenização: divide palavras em subpalavras (ex:
# "cardiovascular" -> "cardio" + "##vascular") e mapeia cada token para um ID inteiro
# com base em um vocabulário fixo (~30.522 tokens).
#
# Matematicamente, a tokenização é uma função:
#     tokenize: Σ* -> {1, ..., |V|}^*
# onde Σ é o alfabeto de caracteres e |V| é o tamanho do vocabulário.
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# ============================================================================
# 3. PRÉ-PROCESSAMENTO E TOKENIZAÇÃO EM LOTE
# ============================================================================
def preprocess_data(examples):
    # Aplica o tokenizer a uma lista de textos (batched=True no .map passa listas).
    # Parâmetros:
    #   truncation=True   : se o texto exceder max_length, corta o excedente.
    #   padding="max_length": se o texto for menor, adiciona tokens [PAD] até completar.
    #   max_length=512    : tamanho fixo da sequência (limite arquitetônico do BERT).
    #
    # O tokenizer retorna dicionário com:
    #   input_ids       : IDs inteiros dos tokens (shape: [batch, 512])
    #   attention_mask  : 1 para token real, 0 para [PAD] (shape: [batch, 512])
    #   token_type_ids  : segment IDs (0 para frase única)
    #
    # Ciência da Computação: dataset.map com batched=True aplica a função a lotes
    # de exemplos, aproveitando implementações em Rust (rápidas) e evitando loops
    # lentos em Python puro.
    return tokenizer(examples["text"], truncation=True, padding="max_length", max_length=512)

# Aplica pré-processamento a todo o dataset em lotes.
tokenized_datasets = dataset.map(preprocess_data, batched=True)

# O Trainer do Hugging Face espera a coluna alvo chamada exatamente "labels"
# (não "label") para calcular a função de perda automaticamente.
tokenized_datasets = tokenized_datasets.rename_column("label", "labels")

# Converte as colunas para tensores PyTorch, necessários para o treinamento.
tokenized_datasets.set_format("torch")

# ============================================================================
# 4. CRIAÇÃO DO MODELO (BIOBERT + CABEÇA DE CLASSIFICAÇÃO)
# ============================================================================
# Carrega BioBERT pré-treinado e adiciona uma camada linear (densa) no topo
# com 5 saídas (classes: background, objective, methods, results, conclusions).
# Isso é Transfer Learning: reaproveita representações linguísticas já aprendidas
# e adapta apenas a cabeça (e fine-tuna os pesos base) para a tarefa alvo.
#
# Matemática - Camada de Classificação:
#   Seja h ∈ R^768 o estado oculto do token [CLS] (representação agregada da frase).
#   A cabeça calcula logits: z = W h + b, com W ∈ R^(5×768), b ∈ R^5.
#   z contém as pontuações brutas (não normalizadas) para cada classe.
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=5)

# ============================================================================
# 5. ARGUMENTOS DE TREINAMENTO
# ============================================================================
training_args = TrainingArguments(
    output_dir="./results",                 # Pasta para salvar checkpoints e logs.
    eval_strategy="epoch",                  # Avalia no final de cada época (passada completa pelo treino).
    learning_rate=2e-5,                     # Taxa de aprendizado (tamanho do passo do otimizador).
    per_device_train_batch_size=16,         # Quantidade de exemplos por batch de treino.
    per_device_eval_batch_size=16,          # Quantidade de exemplos por batch de validação.
    num_train_epochs=3,                     # Número de épocas completas.
    weight_decay=0.01,                      # Regularização L2 (penaliza pesos grandes).
)

# ============================================================================
# 6. MATEMÁTICA DO TREINAMENTO (fundo teórico)
# ============================================================================
# Função de perda: Cross-Entropy para classificação multiclasse.
#   L = - Σ_{c=1}^{5} y_c · log(ŷ_c)
# onde y é one-hot (classe verdadeira) e ŷ = softmax(z):
#   ŷ_c = e^{z_c} / Σ_{k=1}^{5} e^{z_k}
#
# Otimização: AdamW (Adam com Weight Decay desacoplado).
#   θ_{t+1} = θ_t - η · (m̂_t / (√v̂_t + ε)) - η · λ · θ_t
# onde η é a learning rate, m e v são momentos de primeiro e segundo ordem
# dos gradientes, e λ é o weight_decay.
#
# Backpropagation usa a regra da cadeia para calcular ∇_θ L e atualizar os pesos.

# ============================================================================
# 7. INSTANCIAÇÃO DO TRAINER
# ============================================================================
# O Trainer orquestra todo o loop: forward pass → perda → backward pass → atualização.
# processing_class=tokenizer permite salvar o tokenizer junto com o modelo
# para inferência futura sem perder a configuração de tokenização.
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["validation"],
    processing_class=tokenizer
)

# ============================================================================
# 8. TREINAMENTO E AVALIAÇÃO
# ============================================================================
# trainer.train(): executa as 3 épocas de treinamento sobre o conjunto de treino.
# trainer.evaluate(): roda o modelo sobre validação e retorna métricas (ex: accuracy, loss).
trainer.train()
results = trainer.evaluate()
print("Evaluation Results:", results)

# ============================================================================
# 9. DATA AUGMENTATION POR SINÔNIMOS
# ============================================================================
def augment_text(text):
    # Substitui palavras-chave por sinônimos aleatórios, preservando maiúsculas
    # e pontuação. Técnica de augmentação de dados para aumentar diversidade
    # do treino sem coletar novos exemplos.
    # Dicionário de sinônimos: palavra -> lista de substitutos.
    synonyms = {"cancer": ["tumor", "malignancy"], "study": ["research", "experiment"]}
    # Expressão regular: \w+ captura palavras (alfanuméricos), \W+ captura não-palavras
    # (espaços, pontuação). Juntos separam o texto preservando exatamente espaços
    # e pontuação, permitindo reconstruir a string original com "".join().
    tokens = re.findall(r'\w+|\W+', text)
    new_tokens = []
    for token in tokens:
        lower_token = token.lower()  # normaliza para buscar no dicionário
        if lower_token in synonyms:
            # Escolhe um sinônimo aleatoriamente (distribuição uniforme discreta):
            # P(escolher s_i | w) = 1 / k, onde k = número de sinônimos de w.
            replacement = random.choice(synonyms[lower_token])

            # Preserva maiúscula inicial se o token original começar com maiúscula.
            if token[0].isupper():
                replacement = replacement.capitalize()
            new_tokens.append(replacement)
        else:
            new_tokens.append(token)

    return "".join(new_tokens)

# Aplica augmentação a todos os exemplos do treino.
# Ciência da Computação: list comprehension é sintática açúcar para um loop
# que constrói uma lista de forma concisa e eficiente em Python.
augmented_data = [augment_text(sample["text"]) for sample in dataset["train"]]

# Imprime os 5 primeiros exemplos aumentados para inspeção.
print(augmented_data[:5])