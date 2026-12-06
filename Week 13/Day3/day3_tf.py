import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# =============================================================================
# 1. CARREGAMENTO DO MODELO PRÉ-TREINADO (MOBILENETV2)
# =============================================================================

# MobileNetV2 é uma arquitetura de CNN projetada para dispositivos móveis e
# embarcados. Ela utiliza "Depthwise Separable Convolutions" para reduzir
# drasticamente o número de parâmetros e o custo computacional.
#
# MATEMÁTICA - Convolução Separável em Profundidade:
#   Uma convolução padrão aplica um filtro 3x3 sobre C_in canais de entrada e
#   produz C_out canais de saída. O custo é:
#       O(H * W * C_in * C_out * K * K)
#   Uma convolução separável em profundidade divide isso em duas etapas:
#   1. Depthwise: um filtro KxK por canal de entrada (C_in filtros),
#      custo O(H * W * C_in * K * K).
#   2. Pointwise: uma convolução 1x1 que combina os canais,
#      custo O(H * W * C_in * C_out).
#   O custo total fica aproximadamente:
#       O(H * W * C_in * (K*K + C_out))
#   Reduzindo o custo por um fator de ~ (K*K * C_out) / (K*K + C_out).
#
# PARÂMETROS:
#   weights="imagenet"    -> Carrega pesos treinados no ImageNet (>14M imagens,
#                           1000 classes). Isso é Transfer Learning: reutiliza
#                           características genéricas (bordas, texturas, formas)
#                           aprendidas em um dataset grande.
#   include_top=False     -> Remove a camada de classificação original (1000
#                           classes), mantendo apenas o extrator de features
#                           convolucional (base).
#   input_shape=(224,224,3)-> Dimensões esperadas: altura 224, largura 224,
#                           3 canais (RGB). As imagens serão redimensionadas
#                           para esse tamanho antes de entrar na rede.

base_model = MobileNetV2(weights="imagenet", include_top=False, input_shape=(224, 224, 3))

# =============================================================================
# 2. CONGELAMENTO DAS CAMADAS (FREEZE)
# =============================================================================

# Definimos layer.trainable = False para todas as camadas da base. Isso impede
# que os pesos dessas camadas sejam atualizados durante o treinamento (backpropagation).
#
# CIÊNCIA DA COMPUTAÇÃO - Transfer Learning vs Fine-tuning:
#   - Transfer Learning (feature extraction): congelamos a base e treinamos apenas
#     a cabeça (classifier). A base atua como um extrator de features fixo.
#   - Fine-tuning: descongelamos algumas camadas da base e treinamos com taxa de
#     aprendizado muito pequena para adaptar as features ao novo domínio.
#
# MOTIVAÇÃO: Como temos poucos dados (provavelmente), atualizar todos os milhões
# de parâmetros da base causaria overfitting. Congelar preserva as características
# genéricas aprendidas no ImageNet e reduz o risco de sobrescrita destrutiva.

for layer in base_model.layers:
    layer.trainable = False

# =============================================================================
# 3. CABEÇA DE CLASSIFICAÇÃO (CLASSIFICATION HEAD)
# =============================================================================

# GlobalAveragePooling2D: reduz cada mapa de características (feature map) de
# dimensão (H, W, C) para um vetor de tamanho C, tirando a média espacial.
#
# MATEMÁTICA - Global Average Pooling (GAP):
#   Para cada canal c do feature map de saída da base (dimensão H x W x C):
#       GAP_c = (1 / (H * W)) * sum_{i=1}^{H} sum_{j=1}^{W} F[i, j, c]
#   Resultado: um vetor de tamanho C (no MobileNetV2, C = 1280).
#
# VANTAGENS em relação a Flatten + Dense:
#   1. Drasticamente menos parâmetros (evita overfitting).
#   2. Força a rede a aprender representações globais da imagem.
#   3. É invariante a pequenas translações do objeto na imagem.

x = GlobalAveragePooling2D()(base_model.output)

# Dense(5, activation="softmax"): camada totalmente conectada com 5 neurônios
# (uma por classe) e ativação softmax.
#
# MATEMÁTICA - Camada Linear (Dense):
#   y = W * x + b, onde W é a matriz de pesos (5 x 1280) e b o vetor de bias (5).
#
# MATEMÁTICA - Softmax:
#   Para um vetor de logits z = (z_1, ..., z_5):
#       softmax(z)_i = exp(z_i) / sum_{j=1}^{5} exp(z_j)
#   Propriedades:
#   - Cada saída está no intervalo (0, 1).
#   - A soma de todas as saídas é 1 (interpretável como distribuição de
#     probabilidade sobre as 5 classes).
#   - É diferenciável em toda parte, permitindo backpropagation.

output = Dense(5, activation="softmax")(x)

# Model: constrói o grafo computacional completo, ligando a entrada da base
# à saída da cabeça de classificação.

model = Model(inputs=base_model.input, outputs=output)

# =============================================================================
# 4. DATA AUGMENTATION E PRÉ-PROCESSAMENTO
# =============================================================================

# ImageDataGenerator: gera batches de dados aumentados em tempo real (on-the-fly)
# a partir de imagens em disco. Isso expande artificialmente o dataset de treino.

datagen = ImageDataGenerator(
    rescale=1./255,           # Normaliza pixels de [0, 255] para [0, 1].
                              # MATEMÁTICA: x' = x / 255. Evita valores grandes
                              # que saturaríam ativações e dificultariam a convergência.

    rotation_range=20,        # Rotaciona a imagem aleatoriamente entre -20 e +20 graus.
    width_shift_range=0.2,    # Translada horizontalmente até 20% da largura.
    height_shift_range=0.2,   # Translada verticalmente até 20% da altura.
    shear_range=0.2,          # Aplica cisalhamento (shear) aleatório.
    zoom_range=0.2,           # Aplica zoom aleatório (afasta ou aproxima a câmera).
    horizontal_flip=True,     # Espelha horizontalmente com 50% de probabilidade.
    validation_split=0.2      # Separa 20% das imagens para validação (mesmo dataset).
)

# CIÊNCIA DA COMPUTAÇÃO - Data Augmentation:
#   Técnica de regularização que cria variações das imagens de treino sem
#   coletar novos dados. Melhora a generalização e reduz overfitting ao expor
#   o modelo a transformações invariantes que ele encontrará no mundo real.

# =============================================================================
# 5. CARREGAMENTO DOS DADOS (TRAIN E VALIDAÇÃO)
# =============================================================================

# flow_from_directory: lê imagens organizadas em subpastas (uma por classe).
#   - target_size=(224,224): redimensiona para o tamanho esperado pelo modelo.
#   - batch_size=32: processa 32 imagens por vez (mini-batch).
#   - class_mode="categorical": rótulos one-hot encoded (ex: [0, 1, 0, 0, 0]).
#   - subset: escolhe se usa a partição de treino ou validação.

train_data = datagen.flow_from_directory(
    "PATH_TO_DATASET",
    target_size=(224, 224),
    batch_size=32,
    class_mode="categorical",
    subset="training"
)

val_data = datagen.flow_from_directory(
    "PATH_TO_DATASET",
    target_size=(224, 224),
    batch_size=32,
    class_mode="categorical",
    subset="validation"
)

# CIÊNCIA DA COMPUTAÇÃO - Mini-batch Gradient Descent:
#   Em vez de usar todo o dataset (Batch GD) ou uma amostra (SGD puro),
#   usamos mini-batches de 32 amostras. Isso oferece:
#   - Estimativa de gradiente com menor variância que SGD puro.
#   - Melhor utilização de memória (GPU processa matrizes em paralelo).
#   - Ruído no gradiente que ajuda a escapar de mínimos locais.

# =============================================================================
# 6. COMPILAÇÃO DO MODELO (OTIMIZADOR, LOSS, MÉTRICAS)
# =============================================================================

# model.compile configura o processo de treinamento.

# Otimizador Adam:
#   Adam (Adaptive Moment Estimation) combina Momentum e RMSProp.
#   Mantém médias móveis do gradiente (m) e do gradiente ao quadrado (v):
#       m_t = beta1 * m_{t-1} + (1 - beta1) * g_t
#       v_t = beta2 * v_{t-1} + (1 - beta2) * g_t^2
#   Com correção de viés (bias correction) e atualização:
#       theta_t = theta_{t-1} - lr * m_hat / (sqrt(v_hat) + epsilon)
#   learning_rate=1e-5: taxa muito pequena porque estamos fazendo fine-tuning
#   em uma rede já treinada; atualizações grandes destruiriam as features úteis.

# Função de perda: categorical_crossentropy
#   MATEMÁTICA - Cross-Entropia Categórica:
#       Para uma amostra com verdadeiro rótulo y (one-hot) e predição p:
#       L = - sum_{i=1}^{5} y_i * log(p_i)
#   Como y é one-hot (apenas um y_i = 1), isso se reduz a:
#       L = - log(p_classe_correta)
#   Interpretação: penaliza fortemente quando o modelo confia errado.
#   É a perda padrão para classificação multi-classe com softmax.

# Métrica: accuracy (acurácia)
#   Fração de amostras onde a classe predita (argmax do softmax) corresponde
#   à classe verdadeira.

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# =============================================================================
# RESUMO DO FLUXO DE TREINAMENTO (Backpropagation)
# =============================================================================
#
# 1. Forward pass: imagem -> base MobileNetV2 (features) -> GAP -> Dense -> softmax -> predição.
# 2. Cálculo da perda: compara predição com rótulo verdadeiro via cross-entropy.
# 3. Backward pass (backpropagation): calcula gradiente dL/dtheta via regra da cadeia.
# 4. Atualização de pesos: Adam atualiza apenas os pesos da cabeça (Dense), pois
#    a base está congelada (trainable=False).
# 5. Repete por épocas até convergência.