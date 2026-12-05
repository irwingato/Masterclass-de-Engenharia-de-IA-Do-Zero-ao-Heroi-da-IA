import torch
import torchvision.models as models
import torch.nn as nn
from torchvision import datasets, transforms
import torch.optim as optim

# torch: computação tensorial com GPU e diferenciação automática (autograd).
# torchvision.models: modelos de visão pré-treinados (ResNet50, etc.).
# torch.nn: módulos para construir redes (camadas, funções de perda).
# torchvision.datasets e transforms: carregamento e pré-processamento.
# torch.optim: otimizadores (Adam, SGD, etc.).

# Carrega ResNet50 com pesos pré-treinados no ImageNet.
# Arquitetura baseada em blocos residuais: y = F(x) + x, o que permite treinar
# redes profundas mitigando o problema do vanishing gradient.
model = models.resnet50(pretrained=True)

# Congela todos os parâmetros: requires_grad=False desativa o acompanhamento
# de gradientes. Eles não serão atualizados pelo otimizador, preservando
# características genéricas aprendidas no ImageNet.
for param in model.parameters():
    param.requires_grad = False

# Substitui a última camada totalmente conectada (fc) para a nova tarefa (5 classes).
# num_features = número de entradas da camada fc original (2048 no ResNet50).
num_features = model.fc.in_features
# nn.Sequential encadeia camadas executando-as em ordem.
# nn.Linear(num_features, 256): z = W·x + b (redução de dimensionalidade).
# nn.ReLU(): a' = max(0, z), introduz não-linearidade.
# nn.Dropout(0.4): durante o treino, zera aleatoriamente 40% dos neurônios.
# Regularização que evita sobreajuste (co-adaptação de neurônios).
# No modo avaliação (model.eval()), o Dropout é desativado.
# nn.Linear(256, 5): projeta para 5 classes (logits brutos).
# nn.Softmax(dim=1): distribuição de probabilidade sobre as classes para cada
# amostra no batch (dim=1 aplica ao longo da dimensão das classes).
model.fc = nn.Sequential(
    nn.Linear(num_features, 256),
    nn.ReLU(),
    nn.Dropout(0.4),
    nn.Linear(256, 5),
    nn.Softmax(dim=1)
)

# Imprime a arquitetura completa do modelo.
print(model)

# Transformações aplicadas a cada imagem.
# transforms.Compose encadeia transformações.
# transforms.Resize((224, 224)): redimensiona imagem.
# transforms.ToTensor(): converte PIL/numpy para tensor FloatTensor e escala
# pixels de [0, 255] para [0, 1].
# transforms.Normalize(mean, std): padroniza cada canal: x' = (x - mean) / std.
# Valores do ImageNet: mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225].
# Centraliza dados em torno de 0 com variância 1, ajudando convergência.
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ImageFolder carrega imagens organizadas em pastas (uma pasta por classe)
# e atribui rótulos inteiros automaticamente.
train_data = datasets.ImageFolder("PATH_TO_FOLDER_TRAIN", transform=transform)
val_data = datasets.ImageFolder("PATH_TO_FOLDER_VAL", transform=transform)

# DataLoader itera sobre o dataset em batches.
# batch_size=32, shuffle=True para treino (evita que a rede aprenda a ordem).
# shuffle=False para validação (reprodutibilidade).
train_loader = torch.utils.data.DataLoader(train_data, batch_size=32, shuffle=True)
val_loader = torch.utils.data.DataLoader(val_data, batch_size=32, shuffle=False)

# Função de perda: CrossEntropyLoss combina LogSoftmax + NLLLoss.
# Espera logits (saída bruta, sem softmax) e rótulos inteiros.
# L = -log(exp(z_y) / Σ_j exp(z_j)), onde y é a classe verdadeira.
criterion = nn.CrossEntropyLoss()
# Otimizador Adam com taxa de aprendizado 0.001.
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Loop de treinamento imperativo (PyTorch é imperativo, diferentemente do Keras).
for epoch in range(10):
    model.train()  # ativa modo treino (dropout ativo, batch norm usa estatísticas do batch)
    for inputs, labels in train_loader:
        optimizer.zero_grads()  # zera gradientes acumulados (PyTorch acumula por padrão)
        outputs = model(inputs)   # forward pass
        loss = criterion(outputs, labels)  # calcula perda
        loss.backward()           # backpropagation: autograd computa ∂L/∂w
        optimizer.step()          # atualiza pesos: w ← w - η·ĝ

    print(f"Epoch {epoch+1}, loss: {loss.item()}")

# Fine-tuning: descongela apenas o bloco layer4 (últimas camadas convolucionais).
# Permite adaptação ao novo dataset com menor risco de destruir características genéricas.
for name, param in model.named_parameters():
    if "layer4" in name:
        param.requires_grad = True

# Avaliação.
model.eval()  # desativa dropout e usa estatísticas populacionais do batch norm
correct = 0
total = 0
# torch.no_grad() desativa construção de grafo de computação (economiza memória,
# não há backprop).
with torch.no_grad():
    for inputs, labels in val_loader:
        outputs = model(inputs)  # forward pass
        _, predicted = torch.max(outputs, 1)  # pega classe com maior logit
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

# Acurácia = fração de predições corretas.
print(f"Val Accuracy: {100 * correct / total:.2f}%")