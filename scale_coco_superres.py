"""
Readequação de Dataset COCO

Este script é responsável por atualizar os arquivos de anotação (JSON) no formato 
COCO após o processo de Super-Resolução das imagens do dataset. Ele ajusta de 
forma proporcional as dimensões das imagens, as coordenadas das bounding boxes (BBOX) 
e recalcula a área dos objetos com base em um fator de escala linear configurável.

Funcionamento:
  1. Varre recursivamente a pasta de entrada mapeando a estrutura de diretórios (ex: folds).
  2. Modifica o metadado das imagens: 'width' e 'height' -> multiplicados por 'scale_factor'.
  3. Ajusta os rótulos: 'bbox' [x, y, w, h] -> multiplicado por 'scale_factor'.
  4. Corrige a propriedade 'area' -> multiplicada por ('scale_factor' ao quadrado).
  5. Salva os novos arquivos formatados preservando a árvore original de diretórios.

Dependências:
  - Padrão do Python (json, os, glob)
"""

import json
import os
import glob

# --- CONFIGURAÇÕES ---
# Pasta onde estão os JSONs originais
input_dir = "/home/umberto.pereira/data/mbgv2/v2/coco_json_folds/5folds/40m" 

# Pasta onde serão salvos os JSONs convertidos
output_dir = "/home/umberto.pereira/data/mbgv2_super_res/coco_json_anns"

# Fator de escala (Super Resolução aumentou em 4x)
scale_factor = 4
# ---------------------

def process_json(file_path, save_path):
    try:
        print(f"Lendo: {os.path.basename(file_path)}...", end=" ")
        
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # 1. ATUALIZAR DIMENSÕES DA IMAGEM
        # Isso garante que a ferramenta de tiling saiba o novo tamanho total
        if 'images' in data:
            for img in data['images']:
                # Garante que seja tratado como inteiro
                if 'width' in img:
                    img['width'] = int(img['width'] * scale_factor)
                if 'height' in img:
                    img['height'] = int(img['height'] * scale_factor)

        # 2. ATUALIZAR ANOTAÇÕES (BBOX e AREA)
        if 'annotations' in data:
            count_updates = 0
            for ann in data['annotations']:
                
                # Atualiza BBOX [x, y, w, h]
                # Multiplica cada coordenada pelo fator de escala
                if 'bbox' in ann:
                    ann['bbox'] = [coord * scale_factor for coord in ann['bbox']]
                
                # Atualiza AREA
                # A área cresce ao quadrado (escala * escala)
                if 'area' in ann:
                    ann['area'] = ann['area'] * (scale_factor ** 2)
                
                count_updates += 1
            
            print(f"-> {count_updates} anotações ajustadas.", end=" ")

        # 3. SALVAR ARQUIVO
        # Cria a pasta de destino se não existir
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        with open(save_path, 'w', encoding='utf-8') as f:
            # indent=2 deixa o arquivo legível para conferência humana
            json.dump(data, f, indent=2)
            
        print("[OK]")

    except Exception as e:
        print(f"\n[ERRO] Falha em {file_path}: {e}")

def main():
    # Procura recursivamente todos os .json
    files = glob.glob(os.path.join(input_dir, "**/*.json"), recursive=True)

    if not files:
        print(f"ERRO: Nenhum arquivo .json encontrado em '{input_dir}'")
        return

    print(f"Iniciando conversão de {len(files)} arquivos...")
    print(f"Modo: Escala {scale_factor}x (Bbox * 4, Area * 16)")

    for file_path in files:
        # Calcula o caminho de saída mantendo a estrutura de pastas
        # Ex: anotacoes_originais/fold1/train.json -> anotacoes_super_res/fold1/train.json
        relative_path = os.path.relpath(file_path, input_dir)
        save_path = os.path.join(output_dir, relative_path)
        
        process_json(file_path, save_path)

    print("\nProcesso finalizado com sucesso!")
    print(f"Arquivos salvos em: {output_dir}")

if __name__ == "__main__":
    main()