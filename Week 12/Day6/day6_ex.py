# =============================================================================
# day6_ex.py - Fine-tuning do RoBERTa para classificação de texto (AG News)
# =============================================================================
# Objetivo: ajustar o modelo RoBERTa-base pré-treinado para classificar
# notícias em 4 classes (World, Sports, Business, Sci/Tech).
#
# MATEMÁTICA
# -----------
# - Softmax: ŷ_c = exp(z_c) / Σ_j exp(z_j)   (logits -> probabilidades)
# - Perda (entropia cruzada): L = -Σ_c y_c · log(ŷ_c)
# - Descida do gradiente: θ ← θ - η ∇θ L      (η = taxa de aprendizado)
# - Regularização L2 (weight decay): L + (λ/2)·||θ||²
#
# CIÊNCIA DA COMPUTAÇÃO
# ----------------------
# - Pipeline: carregar dataset -> tokenizar -> preparar -> dividir -> treinar -> avaliar
# - Tokenizer: texto -> IDs de inteiros (subwords)
# - Modelo: Transformer encoder com self-attention softmax(QK^T/sqrt(d))V
# - Trainer abstrai o loop forward/backward, otimizador e checkpointing
#
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import load_dataset

# Carrega o dataset AG News (4 classes: World, Sports, Business, Sci/Tech).
dataset = load_dataset("ag_news")

# Carrega o tokenizer e o modelo RoBERTa-base pré-treinado.
# num_labels=4 cria uma cabeça de classificação com 4 saídas (uma por classe).
tokenizer = AutoTokenizer.from_pretrained("roberta-base")
model = AutoModelForSequenceClassification.from_pretrained("roberta-base", num_labels=4)

# Tokenização: converte texto em IDs de tokens (subwords).
# truncation=True corta textos longos; padding="max_length" preenche até 128 tokens.
def tokenize_function(examples):
    return tokenizer(examples["text"], truncation=True, padding="max_length", max_length=128)

tokenized_datasets = dataset.map(tokenize_function, batched=True)

# Preparação: remove coluna de texto cru, renomeia "label" para "labels"
# (exigido pelo Trainer) e define formato como tensores PyTorch ("torch").
tokenized_datasets = tokenized_datasets.remove_columns(["text"])
tokenized_datasets = tokenized_datasets.rename_column("label", "labels")
tokenized_datasets.set_format("torch")

train_dataset = tokenized_datasets["train"]
test_dataset = tokenized_datasets["test"]

# Hiperparâmetros de treino:
# - learning_rate=2e-5: tamanho do passo na descida do gradiente
# - num_train_epochs=3: passagens completas pelo dataset de treino
# - batch_size=16: amostras por atualização de peso
# - weight_decay=0.01: força da regularização L2
training_args = TrainingArguments(
    output_dir="./results",
    eval_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=3,
    weight_decay=0.01,
    save_steps=500
)

# Trainer gerencia o loop de treinamento e avaliação
# (forward, backward, passo do otimizador, salvamento de checkpoints).
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    processing_class=tokenizer
)

# Train model
# Executa o treinamento (múltiplas épocas sobre o dataset de treino).
trainer.train()

# Avalia o modelo no conjunto de teste e imprime as métricas de desempenho.
results = trainer.evaluate()
print("Evaluation Results:", results)