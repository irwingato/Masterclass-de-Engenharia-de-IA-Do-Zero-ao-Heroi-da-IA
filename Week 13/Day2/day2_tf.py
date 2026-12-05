import os
# Suprime logs de INFO e WARNING do TensorFlow (nível 2 = apenas erros).
# Isso evita mensagens como "oneDNN custom operations are on" no console.
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
# Desativa otimizações oneDNN da Intel para evitar avisos de diferença
# de ponto flutuante por ordem de computação.
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Carrega ResNet50 pré-treinado no ImageNet (1,2M imagens, 1000 classes).
# weights="imagenet" usa pesos já treinados (transfer learning).
# include_top=False remove a camada classificadora final (1000 classes),
# mantendo apenas a base convolucional extratora de características.
# input_shape=(224, 224, 3): altura, largura e canais RGB esperados pelo modelo.
base_model = ResNet50(weights="imagenet", include_top=False, input_shape=(224, 224, 3))

# Congela todas as camadas da base: trainable=False impede que os pesos
# sejam atualizados durante a retropropagação. Preserva características
# genéricas (bordas, texturas) aprendidas no ImageNet e evita sobreajuste.
for layer in base_model.layers:
    layer.trainable = False

# Cabeça de classificação personalizada para o novo problema (5 classes).
# Flatten transforma o mapa de características 3D (h, w, c) em vetor 1D
# de tamanho h * w * c, necessário para camadas densas (fully connected).
x = Flatten()(base_model.output)
# Dense(256, relu): camada totalmente conectada. Operação: z = W·a + b;
# a' = relu(z) = max(0, z). ReLU introduz não-linearidade e é barata.
x = Dense(256, activation='relu')(x)
# Dense(5, softmax): camada de saída com 5 neurônios (uma por classe).
# Softmax: σ(z)_i = exp(z_i) / Σ_j exp(z_j). Produz distribuição de
# probabilidade (valores em [0,1] que somam 1).
output = Dense(5, activation="softmax")(x)

# Constrói o modelo funcional: entrada = imagem, saída = probabilidades.
model = Model(inputs=base_model.input, outputs=output)

# Compila o modelo definindo otimizador, função de perda e métrica.
# 'adam': algoritmo adaptativo que combina Momentum e RMSProp, ajustando
# a taxa de aprendizado por parâmetro usando momentos de primeira e
# segunda ordem dos gradientes.
# 'categorical_crossentropy': perda para classificação multiclasse com
# rótulos one-hot. L = -Σ_c y_c·log(p_c), penalizando previsões confiantes
# e erradas. 'accuracy': fração de predições corretas.
model.compile(optimizer='adam', loss="categorical_crossentropy", metrics=['accuracy'])

# Imprime a arquitetura: camadas, shapes de saída e contagem de parâmetros.
model.summary()

# Preparação dos dados.
# ImageDataGenerator gera lotes (batches) de imagens em tempo real a partir
# de pastas, aplicando pré-processamento sob demanda (economiza RAM).
# rescale=1./255 normaliza pixels de [0, 255] para [0, 1]. Redes convergem
# melhor com entradas em escala pequena e parecida.
# validation_split=0.2 reserva 20% dos dados para validação (detecta sobreajuste).
datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

# Gerador de treino: pega 80% dos dados (subset="training").
# target_size=(224, 224) redimensiona imagens para o tamanho esperado.
# batch_size=32 processa 32 imagens por vez (afeta memória da GPU e estabilidade
# do gradiente: batch maior = gradiente mais estável, mais memória).
# class_mode="categorical" retorna rótulos one-hot.
train_data = datagen.flow_from_directory(
    "PATH_TO_DATASET",
    target_size=(224, 224),
    batch_size=32,
    class_mode="categorical",
    subset="training"
)

# Gerador de validação: pega 20% dos dados (subset="validation").
val_data = datagen.flow_from_directory(
    "PATH_TO_DATASET",
    target_size=(224, 224),
    batch_size=32,
    class_mode="categorical",
    subset="validation"
)

# Treinamento: 10 épocas (10 passadas completas pelo dataset de treino).
# Para cada época: forward pass (gera predições), cálculo da perda,
# backward pass (backpropagation via regra da cadeia: ∂L/∂w camada por camada
# do fim para o início) e atualização dos pesos (w ← w - η·ĝ com Adam).
# steps_per_epoch = número de batches por época.
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=10,
    steps_per_epoch=len(train_data),
    validation_steps=len(val_data)
)

# Fine-tuning: descongela as últimas 5 camadas convolucionais do ResNet.
# Camadas iniciais detectam bordas genéricas; camadas finais são mais
# específicas de classe. Ajustá-las adapta o modelo ao novo domínio sem
# destruir todo o conhecimento prévio.
for layer in base_model.layers[-5:]:
    layer.trainable = True

# Recompila com taxa de aprendizado muito menor (1e-5) para não destruir
# os pesos pré-treinados com atualizações bruscas durante o fine-tuning.
# Nota: há um digito de digitação no original ("categorial" em vez de "categorical").
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5), loss="categorial_crossentropy", metrics=["accuracy"])

# Avaliação nos dados de validação: forward pass sem atualizar pesos.
# Retorna perda e acurácia no conjunto de validação.
val_loss, val_accuracy = model.evaluate(val_data)