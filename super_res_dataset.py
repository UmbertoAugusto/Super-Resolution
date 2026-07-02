"""
Módulo de Execução de Super-Resolução: Upscaling de Imagens via Real-ESRGAN

Este script é responsável pelo processamento visual do pipeline de Super-Resolução.
Ele varre recursivamente um diretório de imagens de baixa resolução, aplica o modelo
deep learning Real-ESRGAN (escala ajustável) utilizando aceleração por GPU (CUDA), e 
salva os resultados preservando integralmente a estrutura original de subpastas.

Funcionamento:
  1. Inicializa o ambiente de execução priorizando o uso de GPU (CUDA).
  2. Carrega a arquitetura RealESRGAN e faz o download dos pesos pré-treinados.
  3. Varre o diretório 'input_root' utilizando os.walk para mapear todas as imagens.
  4. Implementa verificação de checkpoint (ignora arquivos já processados na pasta destino).
  5. Realiza a inferência e converte imagens para o espaço de cor RGB antes do salvamento.

Dependências:
  - PyTorch (torch)
  - RealESRGAN (pip install huggingface_hub para download dos pesos, se necessário)
  - Pillow (PIL)
"""


import torch
from RealESRGAN import RealESRGAN
from PIL import Image
import os
import sys

# --- CONFIGURAÇÕES ---
# Caminho da pasta RAIZ onde estão os subdiretórios com as originais
input_root = "/home/umberto.pereira/data/mbgv2a/frames" 

# Caminho da pasta RAIZ onde será recriada a estrutura
output_root = "/home/umberto.pereira/data/mbgv2_super_res/frames"

scale = 4
# ---------------------

def main():
    # 1. Configura GPU
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"[INIT] GPU Detectada: {torch.cuda.get_device_name(0)}")
    else:
        print("[AVISO] GPU não detectada! O processo será lento.")
        device = torch.device('cpu')

    # 2. Carrega Modelo
    print("[INIT] Carregando modelo RealESRGAN...", flush=True)
    model = RealESRGAN(device, scale=scale)
    model.load_weights('weights/RealESRGAN_x4.pth', download=True)
    
    print(f"[INIT] Iniciando varredura em: {input_root}", flush=True)

    # 3. Caminha pelos diretórios (Recursividade)
    # os.walk vai entrar em cada subpasta automaticamente
    total_processed = 0
    total_errors = 0

    for root, dirs, files in os.walk(input_root):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')):
                
                # Caminho completo da imagem original
                input_path = os.path.join(root, file)
                
                # Lógica para manter a estrutura de pastas:
                # 1. Descobre o caminho relativo (ex: "subpasta_A/imagem1.jpg")
                relative_path = os.path.relpath(root, input_root)
                
                # 2. Cria o caminho de destino correspondente
                output_dir = os.path.join(output_root, relative_path)
                
                # 3. Garante que a pasta de destino exista
                os.makedirs(output_dir, exist_ok=True)
                
                # 4. Define o nome do arquivo de saída
                output_path = os.path.join(output_dir, file)

                # Verifica se já existe para não refazer (opcional, bom para retomar)
                if os.path.exists(output_path):
                    print(f"[PULAR] Já existe: {output_path}")
                    continue

                try:
                    # Processamento
                    print(f"Processando: {input_path} ...", end=" ", flush=True)
                    image = Image.open(input_path).convert('RGB')
                    sr_image = model.predict(image)
                    sr_image.save(output_path)
                    
                    print(f"-> Salvo em: {output_path}")
                    total_processed += 1
                    
                except Exception as e:
                    print(f"\n[ERRO] Falha em {input_path}: {e}")
                    total_errors += 1
                    # Não para o script, apenas registra o erro e continua

    print("="*30)
    print(f"[FINALIZADO] Total processado: {total_processed}")
    print(f"[FINALIZADO] Total erros: {total_errors}")

if __name__ == "__main__":
    main()