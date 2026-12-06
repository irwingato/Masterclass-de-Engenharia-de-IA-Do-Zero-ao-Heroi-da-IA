import torch
import torchvision.models as models
import torch.nn as nn
from torchvision import datasets, transforms
import torch.optim as optim

# =============================================================================
# 1. CARREGAMENTO DO MODELO PRÉ-TREINADO (MOBILENETV2)
# =============================================================================

# Carrega MobileNetV2 com pesos do ImageNet.
# weights=models.MobileNet_V2_Weights.IMAGENET1K_V1 é a API moderna do torchvision
# (substitui o parâmetro depreciado pretrained=True).
#
# MATEMÁTICA E CIÊNCIA DA COMPUTAÇÃO - Transfer Learning:
#   MobileNetV2 usa blocos de "Inverted Residuals with Linear Bottlenecks":
#   1. Expansão 1x1 (aumenta canais).
#   2. Convolução depthwise 3x3 (filtra espacialmente).
#   3. Projeção 1x1 linear (reduz canais, sem não-linearidade).
#   Conexões residuais são adicionadas quando as dimensões batem.
#
#   Transfer learning reutiliza esses filtros treinados no ImageNet (>1M imagens,
#   1000 classes) como extrator de características genéricas (bordas, texturas,
#   partes de objetos), evitando treinar do zero com poucos dados.

model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)

# =============================================================================
# 2. CONGELAMENTO DAS CAMADAS DA BASE
# =============================================================================

# requires_grad = False diz ao PyTorch para NÃO calcular gradientes para esses
# parâmetros durante o backward pass. Eles ficam fixos durante o treinamento.
#
# CIÊNCIA DA COMPUTAÇÃO:
#   - Economia de memória: não armazena gradientes para camadas congeladas.
#   - Economia de computação: pula essas camadas no backward pass.
#   - Regularização: evita que o modelo "esqueça" as features aprendidas no
#     ImageNet quando temos poucos dados de treino.

for param in model.parameters():
    param.requires_grad = False

# =============================================================================
# 3. SUBSTITUIÇÃO DA CAMADA DE CLASSIFICAÇÃO (HEAD)
# =============================================================================

# O classificador original do MobileNetV2 tem saída para 1000 classes (ImageNet).
# Substituímos a última camada linear por uma com 5 saídas (nossas classes).
#
# MATEMÁTICA - Camada Linear (Fully Connected):
#   y = W * x + b
#   Onde W está em R^{5 x in_features} e b em R^5.
#
#   model.classifier[1] é a segunda camada do classificador (a linear final).
#   Usamos in_features da camada original para manter compatibilidade de
#   dimensões com o vetor de features de saída do MobileNetV2 (1280 features).

model.classifier[1] = nn.Linear(model.classifier[1].in_features, 5)

# =============================================================================
# 4. TRANSFORMAÇÕES DE PRÉ-PROCESSAMENTO E AUMENTO DE DADOS
# =============================================================================

# Compose: encadeia múltiplas transformações em um pipeline, aplicando-as
# sequencialmente a cada imagem.

# Transformações de TREINO (com aumento de dados / data augmentation):

train_transform = transforms.Compose([
    transforms.RandomRotation(20),        # Rotação aleatória entre -20° e +20°.
    transforms.RandomHorizontalFlip(),    # Espelhamento horizontal com p=0.5.
    transforms.RandomResizedCrop(224),    # Corta região aleatória e redimensiona para 224x224.
    transforms.ToTensor(),                # Converte imagem PIL/numpy [0,255] para tensor float [0,1]
                                         # e reorganiza de (H, W, C) para (C, H, W).
    transforms.Normalize(                 # Padronização (z-score normalization):
        mean=[0.485, 0.465, 0.406],       # Média por canal (valores do ImageNet).
        std=[0.229, 0.224, 0.225]         # Desvio padrão por canal (valores do ImageNet).
    )
])

# MATEMÁTICA - Normalização (Padronização):
#   Para cada canal c e pixel (i, j):
#       x'_c[i,j] = (x_c[i,j] - mean_c) / std_c
#   Isso centraliza os dados em 0 e escala para variância ~1, o que:
#   - Acelera a convergência do gradiente (superfície de perda mais simétrica).
#   - Evita que canais com valores maiores dominem o gradiente.

# Transformações de VALIDAÇÃO (sem aumento, apenas redimensionamento e normalização):

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),        # Redimensiona diretamente para 224x224.
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.465, 0.406], std=[0.229, 0.224, 0.225])
])

# CIÊNCIA DA COMPUTAÇÃO - Data Augmentation:
#   Aumenta artificialmente o tamanho e variedade do treino aplicando
#   transformações geométricas e fotométricas aleatórias. Melhora a
#   generalização e reduz overfitting. Não usamos na validação para ter
#   uma estimativa imparcial do desempenho.

# =============================================================================
# 5. CARREGAMENTO DOS DATASETS E DATALOADERS
# =============================================================================

# ImageFolder: lê imagens de um diretório onde cada subpasta é uma classe.
#   - Aplica a transformação (transform) a cada imagem ao carregar.

train_data = datasets.ImageFolder("TRAINING_IMAGE_FOLDER", transform=train_transform)
val_data = datasets.ImageFolder("Validation_IMAGE_FOLDER", transform=val_transform)

# DataLoader: encapsula o dataset e fornece batches de dados de forma eficiente.
#   - batch_size=32: 32 amostras por batch (mini-batch gradient descent).
#   - shuffle=True/False: embaralha (treino) ou não (validação) a ordem das amostras.
#   - Usa multiprocessing para carregar dados em paralelo enquanto a GPU computa.

train_loader = torch.utils.data.DataLoader(train_data, batch_size=32, shuffle=True)
val_loader = torch.utils.data.DataLoader(val_data, batch_size=32, shuffle=False)

# CIÊNCIA DA COMPUTAÇÃO - Mini-batch:
#   O gradiente é calculado sobre um subconjunto (batch) em vez do dataset todo.
#   Vantagens: uso eficiente de memória GPU (paralelismo matricial), estimativa
#   de gradiente com ruído que ajuda a escapar de mínimos locais, e atualizações
#   mais frequentes dos pesos.

# =============================================================================
# 6. FUNÇÃO DE PERDA E OTIMIZADOR
# =============================================================================

# CrossEntropyLoss: combina LogSoftmax + NLLLoss (Negative Log-Likelihood).
#
# MATEMÁTICA - Cross-Entropia com Logits:
#   Seja z o vetor de logits (saída bruta da rede, antes do softmax) e y a
#   classe verdadeira (índice inteiro, não one-hot).
#       p = softmax(z)
#       L = -log(p_y) = -log( exp(z_y) / sum_j exp(z_j) )
#           = log(sum_j exp(z_j)) - z_y
#   O PyTorch calcula isso de forma numericamente estável (log-sum-exp trick).
#
#   Interpretação: quanto menor a probabilidade atribuída à classe correta,
#   maior a perda. Força o modelo a aumentar a probabilidade da classe verdadeira.

criterion = nn.CrossEntropyLoss()

# Adam: otimizador adaptativo que combina Momentum (primeiro momento) e
# RMSProp (segundo momento).
#
# MATEMÁTICA - Adam:
#   g_t = gradiente da perda em relação aos parâmetros no passo t.
#   m_t = beta1 * m_{t-1} + (1 - beta1) * g_t              (média móvel do gradiente)
#   v_t = beta2 * v_{t-1} + (1 - beta2) * g_t^2            (média móvel do gradiente ao quadrado)
#   m_hat = m_t / (1 - beta1^t)                            (correção de viés)
#   v_hat = v_t / (1 - beta2^t)
#   theta_t = theta_{t-1} - lr * m_hat / (sqrt(v_hat) + epsilon)
#
#   lr=1e-4: taxa de aprendizado maior que no TF porque aqui só treinamos a
#   cabeça (classifier), não a base congelada. Taxas pequenas ainda são
#   recomendadas para não destruir as features já aprendidas.

optimizer = optim.Adam(model.parameters(), lr=1e-4)

# CIÊNCIA DA COMPUTAÇÃO - otimizador adaptativo:
#   Ajusta a taxa de aprendizado por parâmetro (parâmetros com gradientes
#   grandes recebem atualizações menores, e vice-versa). Isso acelera a
#   convergência e reduz a necessidade de ajustar manualmente a taxa.

# =============================================================================
# 7. LOOP DE TREINAMENTO
# =============================================================================

for epoch in range(10):           # 10 épocas (passadas completas pelo dataset de treino).
    model.train()                 # Coloca o modo treino (ativa dropout, batch norm em modo treino, etc.)

    for inputs, labels in train_loader:
        # inputs: batch de imagens (batch_size, 3, 224, 224).
        # labels: vetor de classes (batch_size,) com índices inteiros.

        optimizer.zero_grad()     # Zera os gradientes acumulados de batches anteriores.
                                   # PyTorch acumula gradientes por padrão; precisamos zerar.

        outputs = model(inputs)   # Forward pass: imagem -> rede -> logits (batch_size, 5).

        loss = criterion(outputs, labels)  # Calcula a perda (cross-entropy).

        loss.backward()           # Backward pass: backpropagation. Calcula dL/dtheta
                                   # para todos os parâmetros com requires_grad=True
                                   # (apenas a cabeça do classificador, pois a base está congelada).

        optimizer.step()          # Atualiza os pesos: theta = theta - lr * gradiente (via Adam).

    print(f"Epoch {epoch+1}, Loss: {loss.item()}")
    # loss.item(): extrai o valor escalar do tensor de perda para exibição.

# =============================================================================
# RESUMO DO FLUXO (Backpropagation)
# =============================================================================
#
# 1. Forward pass: imagem (C,H,W) -> MobileNetV2 base (features 1280-d) -> Linear -> logits (5).
# 2. Perda: CrossEntropy compara logits com rótulo verdadeiro (índice inteiro).
# 3. Backward pass: regra da cadeia calcula gradientes da perda em relação aos pesos.
# 4. Atualização: Adam atualiza apenas os pesos da camada Linear (base congelada).
# 5. Repete por 10 épocas, passando por todo o dataset de treino em mini-batches de 32.