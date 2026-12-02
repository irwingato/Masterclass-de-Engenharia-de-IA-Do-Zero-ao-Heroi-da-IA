# =============================================================================
# day6_ex_openai.py - Geração de texto com a API da OpenAI (GPT-4o-mini)
# =============================================================================
# Objetivo: enviar um prompt ao modelo GPT-4o-mini e gerar um texto curto.
#
# MATEMÁTICA
# -----------
# - Softmax com temperatura: p_i = exp(z_i/T) / Σ_j exp(z_j/T), T = 0.7
#   (T baixo -> saída mais determinística; T alto -> mais aleatória/uniforme)
# - max_tokens limita o comprimento da sequência de saída gerada.
#
# CIÊNCIA DA COMPUTAÇÃO
# ----------------------
# - Modelo: Transformer decoder-only (GPT) que prevê o próximo token autoregressivamente
# - Prompt: mensagens de sistema (instruções) + usuário (pergunta/tarefa)
# - API REST: autenticação via chave, requisição HTTP POST, resposta JSON
#
import os
from openai import OpenAI

# Cria o cliente da OpenAI com a chave de API.
# A chave autentica o usuário nos servidores da OpenAI para permitir chamadas à API.
client = OpenAI(api_key="")
try:
    # Envia a requisição de geração de texto (chat completions) ao modelo GPT-4o-mini.
    # max_tokens=150 limita o tamanho da resposta; temperature=0.7 controla a aleatoriedade.
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Write a short story about a robot learning to cook."}            
        ],
        max_tokens=150,
        temperature=0.7
    )
    
    # Extrai o texto gerado da primeira alternativa (choices[0]) e imprime na tela.
    print("Generated Text:\n", response.choices[0].message.content.strip())
    
except Exception as e:
    # Captura e exibe qualquer erro (ex.: chave inválida, sem rede, cota excedida).
    print(f"An error occurred: {e}")