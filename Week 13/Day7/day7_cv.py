from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D

# =============================================================================
# DAY 7 - VISÃO COMPUTACIONAL: Classificação de Imagens com Transfer Learning
# Objetivo: construir um classificador binário (ex: gato vs cachorro) reutilizando
# a rede ResNet50 pré-treinada no ImageNet.
# =============================================================================

# ImageDataGenerator: gera lotes de imagens a partir de pastas, aplicando
# pré-processamento e data augmentation (aumento de dados) em tempo real.
from tensorflow.keras.preprocessing.image import ImageDataGenerator
# ResNet50: arquitetura convolucional profunda com 50 camadas, pré-treinada em
# mais de 1 milhão de imagens do ImageNet (1000 classes).
from tensorflow.keras.applications import ResNet50
# Model: constrói modelos usando a API funcional do Keras (grafo de computação).
from tensorflow.keras.models import Model
# Dense: camada totalmente conectada (cada neurônio conectado a todos da anterior).
# GlobalAveragePooling2D: reduz mapas de características espaciais para um vetor,
# fazendo média espacial por canal.
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D

# -----------------------------------------------------------------------------
# Data augmentation e pré-processamento
# -----------------------------------------------------------------------------
datagen = ImageDataGenerator(
    rescale=1./255,           # Normaliza pixels de [0,255] para [0,1].
                              # Matemática: transformação afim linear x' = x / 255.
                              # Estabiliza gradientes e acelera convergência.
    rotation_range=20,        # Gira imagens aleatoriamente até 20 graus.
                              # Matemática: matriz de rotação 2D com interpolação.
    width_shift_range=0.2,    # Translada horizontalmente até 20% da largura.
    height_shift_range=0.2,   # Translada verticalmente até 20% da altura.
    shear_range=0.2,          # Aplica cisalhamento (transformação afim).
    zoom_range=0.2,           # Aumenta/diminui zoom aleatoriamente (escala em [0.8, 1.2]).
    horizontal_flip=True,     # Espelha horizontalmente com 50% de probabilidade.
                              # Matemática: reflexão x' = largura - 1 - x.
    validation_split=0.2      # Reserva 20% dos dados para validação (sem sobreposição).
)

# Por que data augmentation? Aumenta artificialmente tamanho e variedade do treino,
# forçando o modelo a aprender invariâncias (objeto continua o mesmo mesmo girado,
# virado ou com zoom) e reduzindo overfitting (memorização dos dados de treino).

train_data = datagen.flow_from_directory(
    "PATH TO DATASET",        # Caminho para pasta com subpastas (uma por classe).
    target_size=(224, 224),   # Redimensiona toda imagem para 224x224 pixels.
                              # Uma imagem colorida vira tensor (224, 224, 3).
    batch_size=32,            # Processa 32 imagens por lote (minibatch).
                              # Trade-off: memória GPU vs ruído do gradiente.
    class_mode="binary",      # Rótulos são 0 ou 1 (classificação binária).
    subset="training"         # Usa a parte de treino definida pelo validation_split.
)

val_data = datagen.flow_from_directory(
    "PATH TO DATASET",
    target_size=(224, 224),
    batch_size=32,
    class_mode="binary",
    subset="validation"       # Usa a parte de validação (dados não vistos no treino).
)

# -----------------------------------------------------------------------------
# Modelo base: ResNet50 pré-treinado (Transfer Learning)
# -----------------------------------------------------------------------------
base_model = ResNet50(
    weights="imagenet",       # Carrega pesos aprendidos no ImageNet (>1M imagens, 1000 classes).
                              # Transfer learning: reutiliza conhecimento geral (bordas, texturas, formas).
    include_top=False,        # Remove a camada de classificação original (1000 neurônios + softmax).
                              # Ficamos apenas com o extrator de características convolucional.
    input_shape=(224, 224, 3) # Define tamanho da entrada: altura, largura, canais RGB.
)

# Matemática da ResNet (blocos residuais):
# Cada bloco calcula y = F(x, {W_i}) + x, onde F é a função residual (convoluções +
# normalização + ReLU) e x é a conexão de atalho (skip connection).
# Isso permite treinar redes muito profundas sem desaparecimento do gradiente,
# pois o gradiente flui diretamente através da conexão de atalho.

# Congelamento das camadas (feature extractor fixo)
for layer in base_model.layers:
    layer.trainable = False   # Congela pesos da ResNet50. Apenas as camadas adicionadas
                              # depois serão atualizadas. Evita destruir pesos úteis e
                              # reduz parâmetros treináveis (menos overfitting com poucos dados).

# -----------------------------------------------------------------------------
# Cabeça de classificação (classificador binário)
# -----------------------------------------------------------------------------
x = GlobalAveragePooling2D()(base_model.output)
# GlobalAveragePooling2D: para cada canal do mapa de características (ex: (7,7,2048)),
# calcula a média espacial, resultando em vetor de tamanho 2048.
# Matemática: para canal c, z_c = (1/(H·W)) * soma(f_{i,j,c}). Zero parâmetros treináveis.
# Reduz overfitting comparado a um Flatten (que geraria milhões de parâmetros).

output = Dense(1, activation="sigmoid")(x)
# Dense(1, sigmoid): neurônio único que produz escalar entre 0 e 1.
# Matemática: z = w·x + b, depois ŷ = σ(z) = 1 / (1 + e^{-z}).
# Interpretação: ŷ é a probabilidade estimada de pertencer à classe positiva (ex: 1 = cachorro).

# -----------------------------------------------------------------------------
# Montagem, compilação e treinamento
# -----------------------------------------------------------------------------
model = Model(inputs=base_model.input, outputs=output)
# Cria o modelo completo ligando entrada da ResNet à saída do novo classificador
# (grafo de computação, API funcional do Keras).

model.compile(
    optimizer="adam",         # Adam (Adaptive Moment Estimation): combina descida do
                              # gradiente com momentos adaptativos (1º momento = média
                              # dos gradientes, 2º momento = média dos gradientes ao
                              # quadrado). Ajusta learning rate por parâmetro.
    loss="binary_crossentropy", # Entropia cruzada binária.
                              # Matemática para uma amostra: L = -[ y·log(ŷ) + (1-y)·log(1-ŷ) ].
                              # Penaliza fortemente previsões confiantes e erradas.
    metrics=['accuracy']      # Acurácia = fração de previsões corretas (round(ŷ) == y).
)

history = model.fit(
    train_data,               # Dados de treino (gerados pelo ImageDataGenerator).
    validation_data=val_data, # Dados de validação para monitorar generalização.
    epochs=10                 # 10 épocas (uma época = passagem completa pelo treino).
                              # A cada lote: forward pass, cálculo da perda, backward
                              # pass (backpropagation) e atualização dos pesos via Adam.
)

# -----------------------------------------------------------------------------
# Avaliação
# -----------------------------------------------------------------------------
val_loss, val_accuracy = model.evaluate(val_data)
# evaluate: roda o modelo nos dados de validação SEM atualizar pesos.
# Retorna perda e acurácia de validação, indicando desempenho de generalização.

print(f"Validation Accuracy {val_accuracy}")