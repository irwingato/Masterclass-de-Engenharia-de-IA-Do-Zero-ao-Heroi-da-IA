import torch
import torchvision.models as models

# Carrega o modelo ResNet50 pré-treinado no ImageNet via torchvision.
# torchvision.models fornece arquiteturas clássicas de Visão Computacional
# (ResNet, VGG, AlexNet, etc.) com pesos pré-treinados.
# Transfer Learning: reaproveita representações aprendidas em um dataset grande
# (ImageNet, ~1.2M imagens, 1000 classes) para inicializar uma tarefa alvo,
# reduzindo dados necessários e tempo de convergência.
# ResNet50 = Rede Neural Convolucional profunda (50 camadas) com blocos
# residuais (skip connections): y = F(x) + x, onde F é o bloco convolucional.
# As conexões de desvio mitigam o problema do gradiente desvanecente
# (vanishing gradient) em redes muito profundas.
model = models.resnet50(pretrained=True)

# Imprime a arquitetura completa do modelo (camadas, parâmetros e shapes).
# Útil para inspecionar a topologia antes de modificar ou treinar.
# print(model)

# Congela TODOS os parâmetros do modelo.
# requires_grad = False indica ao Autograd do PyTorch que não deve calcular
# gradientes para esse tensor durante a retropropagação (backward pass).
# Os pesos ficam fixos e não são atualizados pelo otimizador (SGD, Adam, etc.).
# Isso é essencial em Transfer Learning para não destruir características
# genéricas já aprendidas (bordas, texturas, formas).
for param in model.parameters():
    param.requires_grad = False

# Substitui a camada fully connected (classificador final) por uma nova camada
# linear adaptada a uma nova tarefa com 10 classes (ex: CIFAR-10, ou 10 categorias
# específicas do domínio).
# model.fc é a última camada do ResNet50 no torchvision (um nn.Linear).
# in_features = número de neurônios de entrada (dimensão do vetor de features
# extraído pelo backbone convolucional, tipicamente 2048 no ResNet50).
# nn.Linear(num_features, 10) cria uma transformação affine: y = xW + b,
# onde W ∈ R^(num_features x 10) e b ∈ R^10.
# Essa nova camada é inicializada aleatoriamente e será treinada do zero.
num_features = model.fc.in_features
model.fc = torch.nn.Linear(num_features, 10)

# Exibe o modelo modificado com a nova camada de classificação.
# print("Modified Model:\n", model)

# Imprime nome e requires_grad de cada parâmetro nomeado (peso e bias de cada camada).
# Útil para verificar quais camadas estão congeladas e quais serão treinadas.
# for name, param in model.named_parameters():
#     print(f"Layer: {name}, Required Grad: {param.requires_grad}")

# Fine-tuning seletivo: descongela apenas os parâmetros que pertencem ao bloco
# "layer4" (o último bloco residual do ResNet50, mais próximo da saída).
# if "layer4" in name filtra parâmetros cujos nomes contêm "layer4".
# Definir requires_grad = True permite que o otimizador atualize esses pesos
# durante o treino, adaptando representações de alto nível à nova tarefa,
# enquanto camadas anteriores permanecem congeladas.
for name, param in model.named_parameters():
    if "layer4" in name:
        param.requires_grad = True