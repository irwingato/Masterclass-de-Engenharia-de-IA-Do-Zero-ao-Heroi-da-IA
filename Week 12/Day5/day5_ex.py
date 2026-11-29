"""Exemplo didático: classificação de sentimento com BERT e geração com GPT-2.

Dependências esperadas: transformers, datasets, torch e numpy.
O script baixa modelos/dados do Hugging Face e treina o classificador; isso
pode exigir internet, bastante memória e, de preferência, uma GPU.
"""

import os

# Evita apenas o aviso do Hugging Face sobre links simbólicos no Windows.
# Não altera a lógica do treinamento nem concede permissões especiais ao sistema.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import torch
from datasets import DatasetDict, load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


# Sementes fixas tornam divisões e operações aleatórias mais reproduzíveis.
# Não garantem resultados idênticos entre hardware, versões ou operações de GPU.
SEED = 42
MODEL_NAME = "bert-base-uncased"
GPT_MODEL_NAME = "gpt2"
MAX_LENGTH = 512  # Limite de contexto do BERT-base; tokens além dele serão truncados.


def tokenize_function(examples, tokenizer):
    """Converte textos em IDs de tokens e máscaras, sem preencher até 512 tokens.

    WordPiece transforma palavras em unidades menores. `input_ids` são os
    números que identificam essas unidades; `attention_mask` marca quais
    posições são conteúdo (1) e quais seriam preenchimento (0).
    O preenchimento será feito por lote, economizando memória e computação.
    """
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=MAX_LENGTH,
        padding=False,
    )


def compute_accuracy(eval_prediction):
    """Calcula acurácia: proporção de exemplos cuja classe foi prevista corretamente."""
    logits, labels = eval_prediction

    # Cada linha de logits contém um escore por classe. argmax escolhe o maior.
    predicted_labels = np.argmax(logits, axis=-1)

    # Acurácia = número de acertos / número total de exemplos avaliados.
    accuracy = np.mean(predicted_labels == labels)
    return {"accuracy": float(accuracy)}


def train_sentiment_classifier():
    """Treina o BERT, escolhe a melhor época na validação e avalia no teste."""
    # O conjunto IMDB é público. Um token é opcional e serve para autenticar
    # a conta do Hugging Face, caso a variável HF_TOKEN esteja configurada.
    hf_token = os.environ.get("HF_TOKEN")
    dataset_kwargs = {"token": hf_token} if hf_token else {}
    raw_dataset = load_dataset("stanfordnlp/imdb", **dataset_kwargs)

    # Separamos 10% do treino para validação. O teste fica reservado para a
    # avaliação final, evitando escolhê-lo repetidamente durante o treinamento.
    train_validation = raw_dataset["train"].train_test_split(
        test_size=0.10,
        seed=SEED,
    )
    splits = DatasetDict(
        {
            "train": train_validation["train"],
            "validation": train_validation["test"],
            "test": raw_dataset["test"],
        }
    )

    # O sufixo `uncased` indica que o BERT ignora diferenças entre maiúsculas
    # e minúsculas durante a tokenização.
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, token=hf_token)

    # `batched=True` processa vários textos por chamada, reduzindo overhead.
    # Removemos o texto original porque o modelo recebe números, não strings.
    tokenized = splits.map(
        lambda examples: tokenize_function(examples, tokenizer),
        batched=True,
        remove_columns=["text"],
    )

    # Trainer espera que a coluna de rótulo se chame `labels`.
    tokenized = tokenized.rename_column("label", "labels")

    # Preenche apenas até o tamanho do exemplo mais longo de cada lote.
    # A máscara de atenção permite ao Transformer ignorar esses tokens de padding.
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # A cabeça classificadora produz dois logits (escores não normalizados).
    # Softmax converte logits z em probabilidades:
    # P(classe k) = exp(z_k) / soma_j exp(z_j).
    # O treinamento minimiza entropia cruzada, isto é, penaliza previsões
    # que atribuem baixa probabilidade ao rótulo correto.
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        token=hf_token,
    )

    # AdamW ajusta os parâmetros com gradientes; learning_rate controla o
    # tamanho dos passos. Weight decay regulariza os pesos para reduzir overfitting.
    # Avaliar e salvar ao fim de cada época permite restaurar o menor eval_loss.
    training_args = TrainingArguments(
        output_dir="./results",
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=3,
        weight_decay=0.01,
        logging_steps=100,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=2,
        seed=SEED,
        data_seed=SEED,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        data_collator=data_collator,
        processing_class=tokenizer,
        compute_metrics=compute_accuracy,
    )

    # Ajusta os parâmetros do modelo usando apenas o subconjunto de treino.
    trainer.train()

    # O código original chamava `trainer.accelerator()` como se fosse uma
    # função de avaliação. Isso não é a API de avaliação do Trainer: usamos
    # evaluate(), que retorna perda e métricas no conjunto reservado de teste.
    test_metrics = trainer.evaluate(
        eval_dataset=tokenized["test"],
        metric_key_prefix="test",
    )
    print("Resultados da avaliação final:", test_metrics)

    # Guarda os pesos e o tokenizador juntos para inferência posterior.
    trainer.save_model("./results/final_model")
    tokenizer.save_pretrained("./results/final_model")


def generate_with_gpt2():
    """Gera uma continuação de texto usando o modelo causal GPT-2."""
    gpt_tokenizer = AutoTokenizer.from_pretrained(GPT_MODEL_NAME)
    gpt_model = AutoModelForCausalLM.from_pretrained(GPT_MODEL_NAME)

    # GPT-2 não define token de padding por padrão. Reutilizamos o token de fim
    # de sequência (EOS) como padding, convenção comum quando há padding em lote.
    # Neste exemplo há somente uma entrada e nenhuma posição preenchida; por isso
    # sua máscara de atenção é composta apenas por 1s.
    if gpt_tokenizer.eos_token_id is None:
        raise ValueError("O tokenizador do GPT-2 não definiu um token EOS.")
    gpt_tokenizer.pad_token = gpt_tokenizer.eos_token

    input_text = "Once upon a time"
    encoded = gpt_tokenizer(input_text, return_tensors="pt")
    input_ids = encoded["input_ids"].to(gpt_model.device)
    attention_mask = torch.ones_like(input_ids)

    # GPT-2 é autorregressivo: estima P(próximo token | tokens anteriores)
    # e repete esse processo. max_new_tokens limita tokens novos, sem contar
    # os tokens já presentes no prompt.
    output = gpt_model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=50,
        num_return_sequences=1,
        pad_token_id=gpt_tokenizer.eos_token_id,
    )

    generated_text = gpt_tokenizer.decode(output[0], skip_special_tokens=True)
    print("Texto gerado:", generated_text)


def main():
    """Ponto de entrada: executa os dois experimentos em sequência."""
    train_sentiment_classifier()
    generate_with_gpt2()


# Este teste de módulo impede que baixar dados e treinar aconteça ao importar
# o arquivo como biblioteca; a execução direta ainda inicia o programa.
if __name__ == "__main__":
    main()
