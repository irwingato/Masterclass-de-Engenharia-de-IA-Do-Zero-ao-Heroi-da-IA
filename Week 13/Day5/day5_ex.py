import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_scheduler
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score

# =============================================================================
# 1. CARREGAMENTO DO DATASET
# =============================================================================
# load_dataset("imdb") baixa o dataset IMDB do Hugging Face Hub.
# O IMDB contém 50.000 críticas de filmes (25.000 treino, 25.000 teste),
# cada uma com um rótulo binário: 0 = negativo, 1 = positivo.
# Ciência da computação: o Hugging Face `datasets` usa Apache Arrow por baixo,
# o que permite carregar dados maiores que a memória RAM (memória mapeada).
dataset = load_dataset("imdb")

# train_test_split divide os dados em treino e teste (80/20).
# test_size=0.2 reserva 20% para avaliação; random_state=42 garante
# reprodutibilidade (mesma divisão a cada execução).
# Matemática / estatística: separar treino e teste evita "vazamento de dados"
# (data leakage) e superestimativa do desempenho (overfitting otimista).
train_texts, test_texts, train_labels, test_labels = train_test_split(
    dataset['train']['text'], dataset['train']['label'], test_size=0.2, random_state=42
)

# =============================================================================
# 2. TOKENIZAÇÃO
# =============================================================================
# Carrega o tokenizador BERT-base-uncased (uncased = ignora maiúsculas/minúsculas).
# O BERT usa WordPiece, um algoritmo de subpalavras que divide palavras raras
# em fragmentos mais comuns (ex: "playing" -> "play" + "##ing").
# Ciência da computação: reduz o vocabulário (cerca de 30.000 tokens) e permite
# representar qualquer palavra, mesmo fora do vocabulário original.
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

def tokenize_data(texts, labels, tokenizer, max_length=128):
    # tokenizer() converte lista de strings em IDs numéricos.
    # truncation=True corta sequências longas para max_length.
    # padding=True adiciona tokens de preenchimento ([PAD]) até max_length,
    # formando um tensor retangular (batch x sequência), exigido por redes neurais.
    encodings = tokenizer(texts, truncation=True, padding=True, max_length=max_length)
    return {
        "input_ids": encodings["input_ids"],      # IDs dos tokens (inteiros)
        "attention_mask": encodings["attention_mask"],  # 1 = token real, 0 = padding
        "labels": labels                          # rótulo 0 ou 1
    }

train_data = tokenize_data(train_texts, train_labels, tokenizer)
test_data = tokenize_data(test_texts, test_labels, tokenizer)

# =============================================================================
# 3. DATASET PYTORCH
# =============================================================================
# IMDBDataset herda de torch.utils.data.Dataset.
# PyTorch exige apenas dois métodos: __len__ (tamanho) e __getitem__ (acesso por índice).
class IMDBDataset(torch.utils.data.Dataset):
    def __init__(self, data):
        self.input_ids = data["input_ids"]
        self.attention_mask = data["attention_mask"]
        self.labels = data["labels"]

    def __len__(self):
        # Retorna o número de amostras (útil para o DataLoader saber quando acaba a época).
        return len(self.labels)

    def __getitem__(self, idx):
        # Converte listas Python em tensores PyTorch.
        # Ciência da computação: indexação O(1) permite acesso aleatório eficiente.
        return {
            "input_ids": torch.tensor(self.input_ids[idx]),
            "attention_mask": torch.tensor(self.attention_mask[idx]),
            "labels": torch.tensor(self.labels[idx]),
        }

train_dataset = IMDBDataset(train_data)
test_dataset = IMDBDataset(test_data)

# =============================================================================
# 4. DATALOADER
# =============================================================================
# DataLoader envolve o Dataset e fornece:
#   - batch_size=16: agrupa 16 amostras por iteração (processamento em lotes).
#   - shuffle=True: embaralha os dados a cada época (importante para SGD convergir).
# Ciência da computação: lotes permitem paralelização em GPU e atualizações de
# pesos mais estáveis do que um exemplo por vez (estocástico puro).
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=16)

# =============================================================================
# 5. MODELO PRÉ-TREINADO (BERT)
# =============================================================================
# Carrega BERT-base-uncased com uma cabeça de classificação ajustada para
# num_labels=2 (binário: negativo/positivo).
# O BERT é um Transformer encoder-only treinado com MLM (Masked Language Model)
# e NSP (Next Sentence Prediction) em grandes corpora (BooksCorpus + Wikipedia).
# Matemática: a camada de saída é uma transformação linear seguida de softmax:
#   z = W * h + b        (logits, h = representação [CLS] do BERT)
#   p(y=i|x) = exp(z_i) / sum(exp(z_j))
model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2)

# =============================================================================
# 6. OTIMIZADOR E SCHEDULER
# =============================================================================
# Adam (Adaptive Moment Estimation) combina:
#   - Momentum (média móvel dos gradientes: primeira momenta)
#   - RMSProp (média móvel dos gradientes ao quadrado: segunda momenta)
# Matemática (simplificada):
#   m_t = beta1 * m_{t-1} + (1 - beta1) * g_t          (momento 1)
#   v_t = beta2 * v_{t-1} + (1 - beta2) * g_t^2        (momento 2)
#   m_hat = m_t / (1 - beta1^t)                        (correção de viés)
#   v_hat = v_t / (1 - beta2^t)
#   theta_t = theta_{t-1} - lr * m_hat / (sqrt(v_hat) + epsilon)
# lr=2e-5 é uma taxa de aprendizado pequena, comum para fine-tuning de BERT
# (evita destruir os pesos pré-treinados).
optimizer = torch.optim.Adam(model.parameters(), lr=2e-5)

# Scheduler linear com warmup: aquece a taxa de aprendizado nos primeiros
# 10% dos passos e depois decai linearmente até zero.
# num_training_steps = lotes_por_epoca * num_epocas
num_training_steps = len(train_loader) * 3
warmup_steps = int(0.1 * num_training_steps)
scheduler = get_scheduler(
    "linear", optimizer=optimizer, num_warmup_steps=warmup_steps, num_training_steps=num_training_steps
)

# =============================================================================
# 7. DISPOSITIVO (CPU vs GPU)
# =============================================================================
# Seleciona CUDA (NVIDIA GPU) se disponível, senão CPU.
# Ciência da computação: GPUs aceleram operações matriciais (produto ponto,
# convoluções, softmax) por milhares de núcleos em paralelo, essencial para
# treinar Transformers em tempo razoável.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)  # move pesos do modelo para o dispositivo escolhido

# =============================================================================
# 8. LOOP DE TREINAMENTO
# =============================================================================
def train_model():
    model.train()  # ativa dropout e batch norm em modo treino
    for epoch in range(3):  # 3 épocas (passadas completas pelo dataset)
        for batch in train_loader:
            # Move o lote para GPU/CPU
            batch = {k: v.to(device) for k, v in batch.items()}

            # zero_grad() LIMPA os gradientes acumulados antes do backward().
            # Sem isso, PyTorch ACUMULA gradientes (.grad += novo_grad),
            # o que corromperia a atualização de pesos.
            optimizer.zero_grad()

            # Forward pass: passa o lote pelo modelo.
            # O modelo retorna logits e, como labels foram passados, também loss.
            outputs = model(**batch)
            loss = outputs.loss

            # Backward pass: computa gradientes d(loss)/d(parametros) via
            # retropropagação (regra da cadeia do cálculo).
            loss.backward()

            # Atualiza pesos: theta = theta - lr * grad (ajustado pelo Adam).
            optimizer.step()

            # Atualiza a taxa de aprendizado segundo o scheduler.
            scheduler.step()

train_model()

# =============================================================================
# 9. AVALIAÇÃO (F1-SCORE)
# =============================================================================
model.eval()  # desativa dropout e fixa batch norm (modo inferência)
all_preds, all_labels = [], []

# torch.no_grad() desativa o grafo de computação (economia de memória e tempo),
# pois não vamos atualizar pesos nesta fase.
with torch.no_grad():
    for batch in test_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        # argmax escolhe a classe com maior logit (equivalente a softmax + max).
        preds = torch.argmax(outputs.logits, dim=-1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(batch["labels"].cpu().numpy())

# =============================================================================
# MÉTRICA F1-SCORE (Matemática detalhada)
# =============================================================================
# Para cada classe c:
#   Precisão  P_c = TP_c / (TP_c + FP_c)
#   Recall    R_c = TP_c / (TP_c + FN_c)
#   F1_c      = 2 * (P_c * R_c) / (P_c + R_c)
#   onde TP=true positive, FP=false positive, FN=false negative.
# average="weighted" calcula F1 para cada classe e tira a média ponderada
# pelo suporte (número de amostras reais de cada classe), adequado quando
# as classes estão desbalanceadas.
f1 = f1_score(all_labels, all_preds, average="weighted")
print(f"F1-Score: {f1:.4f}")

# =============================================================================
# 10. BLEU SCORE (exemplo adicional)
# =============================================================================
# BLEU (Bilingual Evaluation Understudy) avalia qualidade de tradução/geração
# de texto comparando n-grams da hipótese com referências.
# Matemática simplificada:
#   Precisão de n-grams modificada = (n-grams da hipótese encontrados nas refs) / (total de n-grams da hipótese)
#   Penalidade de brevidade (BP) = exp(1 - ref_len / hyp_len) se hyp_len < ref_len, senão 1
#   BLEU = BP * exp( sum(w_n * log(precisao_n)) )
# Nota: neste exemplo BLEU é ilustrativo (não relacionado à tarefa de classificação do IMDB).
from sacrebleu import BLEU

references = [["this is a test sentence", "this is a sample sentence"]]
hypothesis = ["This is a test"]

bleu = BLEU()
bleu_score = bleu.corpus_score(hypothesis, references).score
print(f"BLEU Score: {bleu_score:.2f}")