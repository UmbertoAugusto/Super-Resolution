"""
Módulo de Avaliação Comparativa de Desempenho: Baseline vs. Super-Resolução

Este script realiza uma análise analítica e comparativa detalhada entre dois pipelines 
de detecção de objetos: um modelo Baseline (imagens normais) e um modelo operando com 
Super-Resolução (SR). Ele mapeia a transição e a evolução das caixas delimitadoras 
(Bounding Boxes), categorizando matematicamente o impacto da Super-Resolução na 
detecção de objetos por vídeo e por frame.

Mapeamento de Transições Calculadas:
  - TP_Mantidos: Verdadeiros Positivos detectados por ambos os modelos.
  - TP_Criados: Objetos que o Baseline perdeu (FN), mas o modelo SR conseguiu detectar.
  - TP_Eliminados: Objetos que o Baseline detectou, mas o modelo SR perdeu.
  - FN_Mantidos: Objetos perdidos por ambos os modelos (erros crônicos).
  - FP_Mantidos: Alvos falsos gerados persistentemente por ambos os modelos.
  - FP_Criados: Alusões ou ruídos que o modelo SR passou a inventar (Falsos Positivos novos).
  - FP_Eliminados: Falsos Positivos gerados pelo Baseline que o modelo SR conseguiu limpar.

Mecânica Matemática:
  1. Extrai chaves semânticas blindadas via Regex (videoXX_frameYYY) para alinhar os conjuntos.
  2. Avalia cada modelo individualmente contra seu respectivo Ground Truth (Gabarito COCO).
  3. Realiza o cruzamento espacial das caixas utilizando a métrica IoU (Intersection over Union), 
     aplicando um fator de escala linear inverso (0.25) para projetar as coordenadas 
     de Super-Resolução de volta ao espaço dimensional da imagem Baseline.
  4. Exporta arquivos de log em formato texto (.txt) discriminando os frames críticos por métrica 
     e uma planilha consolidadora (.csv) com as métricas agregadas por sequência de vídeo.
"""

import json
import os
import re
from collections import defaultdict
import csv

# --- FUNÇÕES AUXILIARES ---

def calculate_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[0] + boxA[2], boxB[0] + boxB[2])
    yB = min(boxA[1] + boxA[3], boxB[1] + boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = boxA[2] * boxA[3]
    boxBArea = boxB[2] * boxB[3]
    
    iou = interArea / float(boxAArea + boxBArea - interArea) if (boxAArea + boxBArea - interArea) > 0 else 0
    return iou

def extract_semantic_key(path_or_id, id_to_filename_dict):
    """Extrai a chave semântica blindada: videoXX_frameYYY"""
    if isinstance(path_or_id, int):
        text = id_to_filename_dict.get(path_or_id, str(path_or_id))
    else:
        text = str(path_or_id)
        
    vid_match = re.search(r'video_?(\d+)', text, re.IGNORECASE)
    vid_num = int(vid_match.group(1)) if vid_match else 0
    
    # regex aprimorado para capturar o frame mesmo se estiver sem o prefixo "frame_"
    frame_match = re.search(r'(?:frame_?)?(\d+)(?:\.\w+)?$', text, re.IGNORECASE)
    frame_num = int(frame_match.group(1)) if frame_match else 0
    
    return f"video{vid_num}_frame{frame_num}"

def get_video_name(semantic_key):
    match = re.search(r'video(\d+)', semantic_key, re.IGNORECASE)
    return f"video{match.group(1)}" if match else "Outros"

def match_boxes(boxesA, boxesB, iou_thresh, scale_B_to_A=1.0):
    matched_B = [False] * len(boxesB)
    pairs = [] 

    for i, boxA in enumerate(boxesA):
        best_iou = 0
        best_j = -1
        for j, boxB in enumerate(boxesB):
            if matched_B[j]: continue
            
            if isinstance(boxB, dict): bB_scaled = [c * scale_B_to_A for c in boxB['bbox']]
            else: bB_scaled = [c * scale_B_to_A for c in boxB]
                
            iou = calculate_iou(boxA, bB_scaled)
            if iou > best_iou:
                best_iou = iou
                best_j = j
                
        if best_iou >= iou_thresh:
            matched_B[best_j] = True
            pairs.append((i, best_j))
            
    return pairs

def evaluate_model(gt_boxes, pred_boxes, iou_threshold):
    pred_boxes = sorted(pred_boxes, key=lambda x: x.get('score', 0), reverse=True)
    gt_matched = [False] * len(gt_boxes)
    fp_preds = [] 
    
    for p in pred_boxes:
        best_iou = 0
        best_gt_idx = -1
        for i, gt in enumerate(gt_boxes):
            if gt_matched[i]: continue
            iou = calculate_iou(p['bbox'], gt)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = i
                
        if best_iou >= iou_threshold:
            gt_matched[best_gt_idx] = True 
        else:
            fp_preds.append(p) 
            
    return gt_matched, fp_preds


# --- FUNÇÃO PRINCIPAL ---

def CompareSuperResModels(gt1_path, gt2_path, pred1_path, pred2_path, output_dir, iou_t1, iou_t2, nms_thresh, scale_factor, conf_thresh):
    
    print("[INFO] Carregando arquivos JSON...")
    with open(gt1_path, 'r') as f: gt1_data = json.load(f)
    with open(gt2_path, 'r') as f: gt2_data = json.load(f)
    with open(pred1_path, 'r') as f: pred1_data = json.load(f)
    with open(pred2_path, 'r') as f: pred2_data = json.load(f)

    id_to_filename_1, id_to_filename_2 = {}, {}
    key_to_log_name = {} 
    
    for img in gt1_data.get('images', []):
        id_to_filename_1[img['id']] = img['file_name']
        key = extract_semantic_key(img['file_name'], {})
        key_to_log_name[key] = os.path.basename(img['file_name'])
        
    for img in gt2_data.get('images', []):
        id_to_filename_2[img['id']] = img['file_name']

    gt1_map, gt2_map = defaultdict(list), defaultdict(list)
    p1_map, p2_map = defaultdict(list), defaultdict(list)

    for ann in gt1_data.get('annotations', []): 
        gt1_map[extract_semantic_key(ann['image_id'], id_to_filename_1)].append(ann['bbox'])
    for ann in gt2_data.get('annotations', []): 
        gt2_map[extract_semantic_key(ann['image_id'], id_to_filename_2)].append(ann['bbox'])

    for p in pred1_data:
        if p.get('score', 1.0) < conf_thresh: continue
        p1_map[extract_semantic_key(p['image_id'], id_to_filename_1)].append(p)
        
    for p in pred2_data:
        if p.get('score', 1.0) < conf_thresh: continue
        p2_map[extract_semantic_key(p['image_id'], id_to_filename_2)].append(p)

    all_keys = set(gt1_map.keys()).union(gt2_map.keys()).union(p1_map.keys()).union(p2_map.keys())

    video_metrics = defaultdict(lambda: {
        'TP_Mantidos': 0, 'TP_Criados': 0, 'TP_Eliminados': 0, 'FN_Mantidos': 0,
        'FP_Mantidos': 0, 'FP_Criados': 0, 'FP_Eliminados': 0
    })
    txt_logs = { 'M1_TP': [], 'M1_FP': [], 'M1_FN': [], 'M2_TP': [], 'M2_FP': [], 'M2_FN': [] }

    # =========================================================
    # DIAGNÓSTICO DE INTEGRIDADE DE DADOS
    # =========================================================
    print("-" * 50)
    print("[DIAGNÓSTICO] CONTAGEM DE CAIXAS POR VÍDEO ANTES DA MATEMÁTICA:")
    diag_counts = defaultdict(lambda: {'gt1':0, 'gt2':0, 'p1':0, 'p2':0})
    for k in all_keys:
        v_name = get_video_name(k)
        diag_counts[v_name]['gt1'] += len(gt1_map[k])
        diag_counts[v_name]['gt2'] += len(gt2_map[k])
        diag_counts[v_name]['p1'] += len(p1_map[k])
        diag_counts[v_name]['p2'] += len(p2_map[k])
        
    for v_name in sorted(diag_counts.keys()):
        c = diag_counts[v_name]
        print(f" -> {v_name}: Gabarito Normal: {c['gt1']} | Gabarito SR: {c['gt2']} | Predições Normal: {c['p1']} | Predições SR: {c['p2']}")
    print("-" * 50)
    # =========================================================

    for img_key in all_keys:
        video_name = get_video_name(img_key)
        log_name = key_to_log_name.get(img_key, img_key)
        
        g1, p1 = gt1_map[img_key], p1_map[img_key]
        g2, p2 = gt2_map[img_key], p2_map[img_key]

        m1_gt_status, m1_fps = evaluate_model(g1, p1, iou_t1)
        m2_gt_status, m2_fps = evaluate_model(g2, p2, iou_t2)

        for is_tp in m1_gt_status: txt_logs['M1_TP' if is_tp else 'M1_FN'].append(log_name)
        for _ in m1_fps: txt_logs['M1_FP'].append(log_name)
            
        for is_tp in m2_gt_status: txt_logs['M2_TP' if is_tp else 'M2_FN'].append(log_name)
        for _ in m2_fps: txt_logs['M2_FP'].append(log_name)

        # CRUZAMENTO
        gt_pairs = match_boxes(g1, g2, iou_thresh=0.10, scale_B_to_A=scale_factor)
        
        for idx1, idx2 in gt_pairs:
            m1_hit, m2_hit = m1_gt_status[idx1], m2_gt_status[idx2]
            
            if m1_hit and m2_hit: video_metrics[video_name]['TP_Mantidos'] += 1
            elif not m1_hit and not m2_hit: video_metrics[video_name]['FN_Mantidos'] += 1
            elif not m1_hit and m2_hit: video_metrics[video_name]['TP_Criados'] += 1
            elif m1_hit and not m2_hit: video_metrics[video_name]['TP_Eliminados'] += 1

        m1_fp_boxes = [fp['bbox'] for fp in m1_fps]
        m2_fp_boxes = [fp['bbox'] for fp in m2_fps]
        fp_pairs = match_boxes(m1_fp_boxes, m2_fp_boxes, iou_thresh=nms_thresh, scale_B_to_A=scale_factor)
        
        fp_mantidos = len(fp_pairs)
        video_metrics[video_name]['FP_Mantidos'] += fp_mantidos
        video_metrics[video_name]['FP_Eliminados'] += len(m1_fps) - fp_mantidos
        video_metrics[video_name]['FP_Criados'] += len(m2_fps) - fp_mantidos

    # --- SALVAMENTO ---
    os.makedirs(output_dir, exist_ok=True)
    
    for log_name, frame_list in txt_logs.items():
        txt_path = os.path.join(output_dir, f"{log_name}_frames.txt")
        frame_list.sort() 
        with open(txt_path, 'w') as f:
            for frame in frame_list: f.write(f"{frame}\n")

    csv_path = os.path.join(output_dir, "comparativo_super_res_metrics.csv")
    headers = ['Video', 'TP_Mantidos', 'TP_Criados (SR Achou)', 'TP_Eliminados (SR Perdeu)', 
               'FN_Mantidos', 'FP_Mantidos', 'FP_Criados (SR Inventou)', 'FP_Eliminados (SR Limpou)']
    
    total_metrics = {k: 0 for k in video_metrics[list(video_metrics.keys())[0]].keys()} if video_metrics else {}
    
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for video in sorted(video_metrics.keys()):
            row = [video]
            metrics = video_metrics[video]
            for key in metrics:
                row.append(metrics[key])
                total_metrics[key] += metrics[key]
            writer.writerow(row)
        writer.writerow([])
        if total_metrics:
            writer.writerow(['TOTAL_FOLD'] + [total_metrics[k] for k in total_metrics])


if __name__ == '__main__':
    # =========================================================================
    # PAINEL DE CONTROLE 
    # =========================================================================
    
    OUTPUT_DIR = "/nfs/proc/projeto.dpcm/Umberto/Results_SuperRes/Analise_Transicoes/test_fold1/val_fold3/"
    
    # 1. GABARITOS (Azul)
    GT_BASELINE = "/nfs/proc/projeto.dpcm/mbgv2a/tire/coco_json_tire/coco_format_test1_tire.json"
    GT_SUPERRES = "/nfs/proc/projeto.dpcm/mbgv2_super_res/tire/coco_json_tire_integer/coco_format_test1_tire.json"
    
    # 2. PREVISÕES DOS MODELOS (Vermelho)
    PRED_BASELINE = "/nfs/proc/projeto.dpcm/Umberto/YOLO/outputs/yolo_tiled_tires_5folds_Bayes_2/test_fold1/val_fold3/test/clean_predictions_original_images.json" # INSIRA A YOLO NORMAL AQUI
    PRED_SUPERRES = "/nfs/proc/projeto.dpcm/Umberto/YOLO/outputs/yolo_super_res_tire_5folds/test_fold1/val_fold3/test/clean_predictions_original_images.json"
    
    # 3. PARÂMETROS MATEMÁTICOS
    IOU_THRESH_BASELINE = 0.3908688653428158      # Limiar para considerar detecção na imagem normal
    IOU_THRESH_SUPERRES = 0.19841649550687313      # Limiar para considerar detecção na imagem com super res
    NMS_MATCH_THRESH = 0.5          # Limiar para comparar FPs entre si
    
    # 4. FATOR DE ESCALA (EXTREMAMENTE IMPORTANTE)
    # Como as imagens de SuperRes cresceram 4x, as caixas precisam ser multiplicadas por 0.25 
    # para voltarem ao mesmo tamanho das caixas da Baseline na hora de calcular o IoU cruzado.
    SCALE_FACTOR_SR_TO_BASELINE = 0.25

    # 5. FILTRO DE CONFIANÇA
    # Como ambos os seus PRED_ estão usando "clean_predictions" (que já foram filtrados no pos-processamento), 
    # podemos deixar o threshold aqui em 0.0 para ele aceitar tudo que o arquivo entregou.
    CONFIDENCE_THRESH = 0.0
    
    # =========================================================================
    
    CompareSuperResModels(GT_BASELINE, GT_SUPERRES, PRED_BASELINE, PRED_SUPERRES, OUTPUT_DIR, 
                          IOU_THRESH_BASELINE, IOU_THRESH_SUPERRES, NMS_MATCH_THRESH, SCALE_FACTOR_SR_TO_BASELINE, CONFIDENCE_THRESH)