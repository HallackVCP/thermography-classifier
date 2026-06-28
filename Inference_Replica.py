import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
import time
import cv2
import numpy as np
import os
import pandas as pd
from torchvision import transforms
from tqdm import tqdm

# --- 1. CONFIGURAÇÕES E CARREGAMENTO DO MODELO PYTORCH ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
def create_pytorch_model():
    model = models.densenet201(weights=None) # Peso 'None' pois carregaremos os treinados
    num_ftrs = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Linear(num_ftrs, 1024),
        nn.ReLU(),
        nn.Dropout(p=0.5),
        nn.Linear(1024, 2) # Ajuste NUM_CLASSES se necessário
    )
    return model

# 2. Instancie o esqueleto do modelo
model2 = create_pytorch_model()

# 3. Carregue os pesos (state_dict) no esqueleto
checkpoint_path = 'BRACIS- resultados-teste-full-features/teste6/trained_model.pt'
model2.load_state_dict(torch.load(checkpoint_path, map_location=device))

# 4. Coloque em modo de avaliação
model2 = model2.to(device)
model2.eval()
input_shape = (224, 224, 3)
def matriz_para_imagem_rgb(caminho_txt, tamanho=(224, 224)):
    try:
        matriz = np.loadtxt(caminho_txt)
        matriz_norm = (matriz - np.min(matriz)) / (np.max(matriz) - np.min(matriz))
        imagem_cinza = (matriz_norm * 255).astype(np.uint8)
        imagem_colorida = cv2.applyColorMap(imagem_cinza, cv2.COLORMAP_JET)
        return cv2.resize(imagem_colorida, tamanho)
    except Exception:
        return None

# Caminho específico do frontal
caminho_frontal = 'Inference-testing/19_img_Static-Frontal_2012-10-31.txt'

# --- 2. FUNÇÃO DE EXTRAÇÃO E INFERÊNCIA ---
def inferir_frontal_pytorch(caminho_txt, model, device):
    # 1. Carregar e converter para o formato que seu modelo PyTorch espera
    img = matriz_para_imagem_rgb(caminho_txt) # Função que você já possui
    if img is None: return None

    # Pré-processamento padrão (Ajuste se o seu modelo PyTorch usar Normalização específica)
    # Exemplo genérico:
    # img_tensor = torch.from_numpy(img.transpose(2, 0, 1)).float().div(255).unsqueeze(0).to(device)
    preprocess = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    img_tensor = preprocess(img).unsqueeze(0).to(device)

    # 2. Inferência
    with torch.no_grad():
        output = model(img_tensor)
        probabilities = torch.softmax(output, dim=1)
        pred = (probabilities[:, 1] > 0.5).long()

    return pred.item()

# --- 3. MEDIÇÃO DO TEMPO ---
print("Iniciando medição do tempo de inferência (Replica Frontal)...")

start_time = time.perf_counter()

# Extração + Inferência
resultado = inferir_frontal_pytorch(caminho_frontal, model2, device)

end_time = time.perf_counter()
tempo_total = end_time - start_time

print(f"Tempo de inferência (Frontal - PyTorch): {tempo_total:.6f} segundos")

# --- 4. SALVAR EM EXCEL ---
df_tempo_replica = pd.DataFrame([{
    'tempo_inferencia': tempo_total
}])

output_dir = 'output'
os.makedirs(output_dir, exist_ok=True)
df_tempo_replica.to_excel(os.path.join(output_dir, 'Tempo_Inferencia_Replica.xlsx'), index=False)