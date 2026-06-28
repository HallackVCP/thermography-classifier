import os
import json
import pickle
import time
import numpy as np
from keras.applications import ResNet50, ResNet101, ResNet152, ResNet50V2, ResNet101V2, ResNet152V2
from keras.applications import DenseNet121, DenseNet169, DenseNet201
from keras.applications import VGG16, MobileNet # Import VGG16 and MobileNet
from keras.models import Model
from keras.layers import GlobalAveragePooling2D
import pandas as pd
import numpy as np
import cv2
import os
import shutil
from sklearn.model_selection import train_test_split
from keras.applications import ResNet50, ResNet101, ResNet152, ResNet50V2, ResNet101V2, ResNet152V2, DenseNet121, DenseNet169, DenseNet201
from keras.applications.resnet_v2 import preprocess_input as preprocess_resnet_v2
from keras.applications.densenet import preprocess_input as preprocess_densenet
from keras.applications.vgg16 import preprocess_input as preprocess_vgg16 # Import VGG16 preprocess
from keras.applications.mobilenet import preprocess_input as preprocess_mobilenet # Import MobileNet preprocess
from tqdm.notebook import tqdm  # Use tqdm.notebook para barras de progresso amigáveis
from keras.models import Model
from keras.layers import GlobalAveragePooling2D
import keras
from keras.applications import DenseNet121
import numpy as np
import cv2
import torch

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


def extrair_features_simples(caminho_imagem, model, preprocess_func):
    """
    Lê a imagem, pré-processa e extrai features em uma única chamada.
    """
    # 1. Carregar e processar a imagem (usando sua lógica matriz_para_imagem_rgb)
    img = matriz_para_imagem_rgb(caminho_imagem)
    if img is None:
        return None

    # 2. Preparar para o modelo (Add batch dimension)
    img_array = np.expand_dims(img, axis=0)
    img_processed = preprocess_func(img_array.astype('float32'))

    # 3. Extrair features
    features = model.predict(img_processed, verbose=0)
    return features.flatten()

base_model_densenet201 = DenseNet201(weights='imagenet', include_top=False, input_shape=input_shape)
modelo_replica_path = 'BRACIS- resultados-teste-full-features/teste6/trained_model.pt'




all_base_models_with_names = [
    ("DenseNet201", base_model_densenet201)
]


print("\n--- 3. Definindo Modelos Extratores ---")
input_shape = (224, 224, 3)
all_base_models = {
    'DenseNet201': (DenseNet201, preprocess_densenet)
}

feature_extractor_models = {}
for name, (model_class, preprocess_func) in all_base_models.items():
    base_model = model_class(weights='imagenet', include_top=False, input_shape=input_shape)
    for layer in base_model.layers:
        layer.trainable = False
    # Adiciona uma camada GlobalAveragePooling2D para extrair características pós-pooling
    x = GlobalAveragePooling2D()(base_model.output)
    feature_extractor_models[name] = {
        "model": Model(inputs=base_model.input, outputs=x),
        "preprocess": preprocess_func
    }
print(f"Modelos prontos: {list(feature_extractor_models.keys())}")

# --- 1. CONFIGURAÇÕES ---
MODELO_PARA_USAR = 'DenseNet201'
dir_modelos_lr = 'BRACIS- resultados-teste-full-features/teste6 BRACIS- resultados-teste-full-features-pre/Modelos-full-features-pre-pooling-pca/'
dir_modelos_svm = 'BRACIS- resultados-teste-full-features/teste6BRACIS- resultados-teste-full-features-pre/Modelos-full-features-pre-pooling-pca'

JSON_PATH = 'BRACIS- resultados-teste-full-features/teste6/f1_scores_ponderacao-LR-DenseNet201.json' # Ajuste para o caminho do seu JSON
# JSON_PATH = 'BRACIS- resultados-teste-full-features/teste6/f1_scores_ponderacao-SVM-DenseNet201.json'


# --- 2. CARREGAR PESOS E THRESHOLD ---
with open(JSON_PATH, 'r') as f:
    config = json.load(f)

best_threshold = config['threshold']
f1_scores = {k: v for k, v in config.items() if k != 'threshold'}
total_f1 = sum(f1_scores.values())

weights = {k: v / total_f1 for k, v in f1_scores.items()}

# --- 3. CARREGAR MODELOS ---
print("Carregando modelos do disco...")
modelos_lr = {
    'Frontal': pickle.load(open(os.path.join(dir_modelos_lr, f'LogisticRegression_Frontal_{MODELO_PARA_USAR}.pkl'), 'rb')),
    'Left45':  pickle.load(open(os.path.join(dir_modelos_lr, f'LogisticRegression_Left45_{MODELO_PARA_USAR}.pkl'), 'rb')),
    'Right45': pickle.load(open(os.path.join(dir_modelos_lr, f'LogisticRegression_Right45_{MODELO_PARA_USAR}.pkl'), 'rb')),
    'Left90':  pickle.load(open(os.path.join(dir_modelos_lr, f'LogisticRegression_Left90_{MODELO_PARA_USAR}.pkl'), 'rb')),
    'Right90': pickle.load(open(os.path.join(dir_modelos_lr, f'LogisticRegression_Right90_{MODELO_PARA_USAR}.pkl'), 'rb'))
}
modelos_svm = {
    'Frontal': pickle.load(open(os.path.join(dir_modelos_svm, f'SVM_Frontal_{MODELO_PARA_USAR}.pkl'), 'rb')),
    'Left45':  pickle.load(open(os.path.join(dir_modelos_svm, f'SVM_Left45_{MODELO_PARA_USAR}.pkl'), 'rb')),
    'Right45': pickle.load(open(os.path.join(dir_modelos_svm, f'SVM_Right45_{MODELO_PARA_USAR}.pkl'), 'rb')),
    'Left90':  pickle.load(open(os.path.join(dir_modelos_svm, f'SVM_Left90_{MODELO_PARA_USAR}.pkl'), 'rb')),
    'Right90': pickle.load(open(os.path.join(dir_modelos_svm, f'SVM_Right90_{MODELO_PARA_USAR}.pkl'), 'rb'))
}

modelo_extrator = feature_extractor_models[MODELO_PARA_USAR]
model = modelo_extrator["model"]
preprocess_func = modelo_extrator["preprocess"]

resultados_tempo = []
caminho_pasta_teste = 'Inference-testing'
angulos = ['Frontal', 'Left45', 'Right45', 'Left90', 'Right90']
caminho_frontal = 'Inference-testing/19_img_Static-Frontal_2012-10-31.txt'
caminho_left45 = 'Inference-testing/19_img_Static-Left45°_2012-10-31.txt'
caminho_left90 = 'Inference-testing/19_img_Static-Left90°_2012-10-31.txt'
caminho_right45 = 'Inference-testing/19_img_Static-Right45°_2012-10-31.txt'
caminho_right90 = 'Inference-testing/19_img_Static-Right90°_2012-10-31.txt'

print("Iniciando medição para o paciente especificado...")

# Dicionário mapeando os ângulos aos seus caminhos fixos
caminhos_paciente = {
    'Frontal': caminho_frontal,
    'Left45': caminho_left45,
    'Right45': caminho_right45,
    'Left90': caminho_left90,
    'Right90': caminho_right90
}

start_time = time.perf_counter()

# --- A) EXTRAÇÃO ---
features_paciente = {}
for angle in angulos:
    # A função extrair_features_simples já cuida de tudo
    features_paciente[angle] = extrair_features_simples(caminhos_paciente[angle], model, preprocess_func)

# --- B) CLASSIFICAÇÃO (Soft Voting) ---
probs = {}
for angle in angulos:
    feat = features_paciente[angle].reshape(1, -1)
    # Selecione modelos_lr ou modelos_svm conforme sua necessidade
    probs[angle] = modelos_svm[angle].predict_proba(feat)
    print(probs[angle])

# Weighted Soft Voting
avg_probs = (probs['Frontal'] * weights['f1_frontal'] +
             probs['Left45']  * weights['f1_left45'] +
             probs['Right45'] * weights['f1_right45'] +
             probs['Right90'] * weights['f1_right90'] +
             probs['Left90']  * weights['f1_left90'])

# Thresholding
pred = (avg_probs[0, 1] >= best_threshold).astype(int)

end_time = time.perf_counter()
tempo_total = end_time - start_time
resultados_tempo.append(tempo_total)
df_tempo = pd.DataFrame(resultados_tempo)

# 2. Definir o diretório de salvamento (usando o mesmo que você utiliza no projeto)
output_dir = 'output'
os.makedirs(output_dir, exist_ok=True)

# 3. Nome do arquivo
excel_filename = f'Tempo_Inferencia_SVM_{MODELO_PARA_USAR}.xlsx'
full_path = os.path.join(output_dir, excel_filename)

# 4. Salvar em Excel
df_tempo.to_excel(full_path, index=False)

print(f"\n✅ Tempos de inferência salvos com sucesso em: {full_path}")

print(f"Tempo total de inferência para este paciente: {tempo_total:.6f} segundos")






