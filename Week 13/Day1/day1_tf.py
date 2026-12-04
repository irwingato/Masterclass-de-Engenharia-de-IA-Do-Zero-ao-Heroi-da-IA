import os

# Suprime mensagens de log do TensorFlow (C++ backend) e oneDNN para manter o
# output limpo no console. TF_CPP_MIN_LOG_LEVEL=2 desativa INFO e WARNING,
# mostrando apenas ERROS. TF_ENABLE_ONEDNN_OPTS=0 desativa otimizações
# oneDNN que podem gerar mensagens adicionais sobre ponto flutuante.
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import tensorflow as tf
from tensorflow.keras.applications import ResNet50

# Instancia o modelo ResNet50 pré-treinado no ImageNet (1.2M imagens, 1000 classes).
# Transfer Learning: reaproveita pesos aprendidos em uma tarefa grande para
# inicializar uma tarefa menor, reduzindo a necessidade de dados e tempo de treino.
# ResNet50 = Rede Neural Convolucional (CNN) com 50 camadas profundas baseada em
# blocos residuais (Residual Blocks), introduzida por He et al. (2015).
model = ResNet50(weights="imagenet")

# Exibe a arquitetura do modelo (camadas, número de parâmetros e shapes dos tensores).
# Útil para inspecionar a topologia da rede antes de treiná-la ou modificá-la.
# model.summary()

# Percorre e imprime o nome e estado de treinabilidade de cada camada.
# Em TensorFlow/Keras, layers.trainable = False congela os pesos da camada
# (não atualizados via backpropagation/descida do gradiente).
# for i, layers in enumerate(model.layers):
#     print(f"Layer {i}: {layers.name}, Trainable: {layers.trainable}")

# Congela todas as camadas exceto as últimas 10.
# model.layers[:-10] cria um slice (fatia) da lista de camadas, excluindo as 10
# últimas. Para cada camada nesse slice, define trainable = False.
# Isso implementa fine-tuning parcial: apenas as camadas finais (mais específicas
# à nova tarefa) serão atualizadas, enquanto as camadas iniciais (detectam bordas,
# texturas, padrões genéricos) permanecem fixas.
for layer in model.layers[:-10]:
    layer.trainable = False
    