from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq
)

# =============================================================================
# 1. CARREGAMENTO DO DATASET
# =============================================================================

# Carrega o dataset de sumarização "cnn_dailymail" (versão 3.0.0).
# Este dataset contém pares (artigo de notícia, resumo/highlight) usados para treinar
# modelos de sumarização abstrativa (abstractive summarization).
# Ciência da computação: um dataset é uma coleção estruturada de exemplos (instâncias),
# cada um com features (entradas) e labels (saídas esperadas).
dataset = load_dataset("abisee/cnn_dailymail", "3.0.0")
print(dataset["train"][0])  # Imprime o primeiro exemplo do conjunto de treino

# Para tradução (comentado)
# dataset = load_dataset("wmt14", "en-fr")

# =============================================================================
# 2. TOKENIZAÇÃO
# =============================================================================

# Carrega o tokenizer pré-treinado do modelo T5-small.
# O tokenizer converte texto bruto em sequências de IDs inteiros (tokens) que o modelo
# consegue processar. É o mapeamento entre o vocabulário humano e o espaço discreto do modelo.
# Matemática: seja V o vocabulário (conjunto finito de tokens). O tokenizer é uma função
# τ: Texto -> V* (sequência de tokens de V).
tokenizer = AutoTokenizer.from_pretrained("t5-small")

# Tokeniza os exemplos para sumarização.
# Esta função é aplicada a lotes (batched=True) de exemplos do dataset.
def tokenize_function(examples):
    # Adiciona o prefixo "summarize: " a cada documento (artigo).
    # No T5, a tarefa é especificada por um prefixo textual ("summarize:", "translate:", etc.),
    # tratando toda tarefa NLP como "texto para texto" (text-to-text).
    inputs = ["summarize: " + doc for doc in examples["article"]]
    
    # Tokeniza os textos de entrada com truncamento a 512 tokens.
    # Truncamento: cortar sequências mais longas que L_max para caber na memória e limitar
    # a complexidade da atenção do Transformer, que é O(n²) no tamanho da sequência n.
    model_inputs = tokenizer(inputs, max_length=512, truncation=True)
    
    # Tokeniza os alvos (resumos/highlights) usando o parâmetro text_target (substituto do antigo as_target_tokenizer).
    labels = tokenizer(text_target=examples["highlights"], max_length=150, truncation=True)
    
    # Atribui os IDs dos tokens dos rótulos ao campo "labels".
    # Estes são os valores alvo (ground truth) usados para calcular a perda (loss) durante o treino.
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

# Aplica a função de tokenização a todo o dataset em lotes (batched).
# O método map transforma cada exemplo bruto em uma representação numérica (IDs de tokens).
# remove_columns descarta as colunas originais de texto bruto ("article", "highlights", "id") para não atrapalhar os lotes.
tokenized_datasets = dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=dataset["train"].column_names
)

# =============================================================================
# 3. MODELO
# =============================================================================

# Carrega o modelo T5-small para sequência-para-sequência (Seq2Seq).
# O T5 (Text-to-Text Transfer Transformer) é baseado na arquitetura Transformer:
# - Encoder: processa a sequência de entrada e produz representações contextuais (embeddings).
# - Decoder: gera a sequência de saída token por token, condicionado ao encoder e aos tokens já gerados.
# Matemática: o Transformer usa self-attention. Para uma sequência de vetores X ∈ R^(n×d),
# Attention(Q, K, V) = softmax(QKᵀ / √d_k) V,
# onde Q, K, V são projeções lineares de X, d_k é a dimensão das chaves, e o √d_k escala
# os logits para evitar saturação do softmax (estabilidade numérica).
# A complexidade da atenção é O(n²·d) no tempo e O(n²) na memória, motivo do truncamento a 512 tokens.
model = AutoModelForSeq2SeqLM.from_pretrained("t5-small")

# DataCollator faz o preenchimento dinâmico (padding) de cada lote para o tamanho da maior sequência
# daquele lote e preenche os tokens de padding dos labels com -100 para serem ignorados no cálculo da loss.
data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)

# =============================================================================
# 4. HIPERPARÂMETROS DE TREINAMENTO
# =============================================================================

# Configura os hiperparâmetros de treinamento específicos para modelos Seq2Seq.
training_args = Seq2SeqTrainingArguments(
    output_dir="./results",           # Pasta para salvar checkpoints (pesos do modelo) e logs.
    eval_strategy="epoch",            # Avalia o modelo no conjunto de validação ao final de cada época.
    learning_rate=2e-5,               # Taxa de aprendizado (η) do otimizador (geralmente AdamW).
    # Matemática: AdamW atualiza os pesos θ por θ <- θ - η * m̂ / (√v̂ + ε) - η * λ * θ,
    # onde m̂ e v̂ são momentos de primeira e segunda ordem dos gradientes, e λ é o weight decay.
    per_device_train_batch_size=8,    # Tamanho do lote (batch) de treino por dispositivo (GPU/CPU).
    # Um lote maior reduz variância do gradiente mas consome mais memória; um lote menor é mais barulhento.
    per_device_eval_batch_size=8,     # Tamanho do lote de avaliação por dispositivo.
    num_train_epochs=3,               # Número de épocas (passagens completas sobre o dataset de treino).
    weight_decay=0.01,                # Decaimento de peso (regularização L2). Penaliza pesos grandes:
    # Matemática: adiciona λ/2 * ||θ||² à função de perda, desencorajando overfitting (modelo muito complexo).
    save_total_limit=2,               # Mantém apenas os 2 melhores checkpoints, economizando disco.
    predict_with_generate=True        # Habilita geração de texto durante a avaliação (útil para métricas de sumarização).
)

# =============================================================================
# 5. TRAINER (LOOP DE TREINAMENTO)
# =============================================================================

# Instancia o Seq2SeqTrainer, que gerencia o loop de treinamento (forward, backward, passo do otimizador, avaliação).
# Ciência da computação: o loop de treinamento itera sobre lotes, faz a propagação da frente (forward pass),
# calcula a perda, propaga o erro de volta (backpropagation) e atualiza os pesos.
trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["validation"],
    processing_class=tokenizer,
    data_collator=data_collator
)

# Executa o treinamento.
# Durante o treino, o modelo aprende a minimizar a entropia cruzada entre a distribuição prevista
# sobre o vocabulário e os tokens alvo (labels), para cada posição da sequência de saída.
trainer.train()

# =============================================================================
# 6. INFERÊNCIA / GERAÇÃO DE RESUMO
# =============================================================================

# Texto de exemplo para gerar um resumo.
sample_text = "The Transformer model has revolutionized NLP by enabling parallel processing of sequences."

# Tokeniza o texto de exemplo com prefixo "summarize: ", retorna tensores PyTorch ("pt")
# e envia os tensores para o mesmo dispositivo onde o modelo está alocado (CPU ou GPU).
inputs = tokenizer("summarize: " + sample_text, return_tensors="pt", max_length=512, truncation=True).to(model.device)

# Gera o resumo usando busca em feixe (beam search).
# num_beams=4: mantém as 4 sequências candidatas mais prováveis em cada etapa de decodificação.
# max_length=150: limita o tamanho do resumo gerado.
# early_stopping=True: para a geração quando todos os feixes atingem o token de fim de sequência (EOS).
# Matemática da busca em feixe: em cada passo t, expande cada uma das B sequências candidatas com todos
# os tokens possíveis do vocabulário, calculando a probabilidade conjunta P(y_1...y_t|x) via regra da cadeia,
# e retém apenas as B sequências com maior probabilidade. É um meio-termo entre busca gulosa (O(1) por passo, subótima)
# e busca exaustiva (O(|V|^t), intratável).
outputs = model.generate(inputs["input_ids"], max_length=150, num_beams=4, early_stopping=True)

# Decodifica os tokens gerados em texto legível, pulando tokens especiais (como <pad>, </s>).
# skip_special_tokens=True remove tokens de controle que não pertencem ao idioma natural.
print("generated Summary: ", tokenizer.decode(outputs[0], skip_special_tokens=True))