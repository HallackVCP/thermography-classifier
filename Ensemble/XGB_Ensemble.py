import json

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
import seaborn as sns
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import Loaded_Data as DL
import pandas as pd
from XGBoost import XGB_Frontal, XGB_Left45, XGB_Right45, XGB_Right90, XGB_Left90
import os
import pickle

def comite(MODELO_PARA_USAR):

    # --- PASSO 2: PREPARAR OS DADOS DE TESTE ---
    print("Preparando os dados de teste...")


    X_frontal_val_xgb = DL.X_val_frontal
    X_left45_val_xgb = DL.X_val_left45
    X_right45_val_xgb = DL.X_val_right45
    X_right90_val_xgb = DL.X_val_right90
    X_left90_val_xgb = DL.X_val_left90

    # Criar as matrizes de features a partir dos dataframes de teste
    X_frontal_test_xgb = DL.X_test_frontal
    X_left45_test_xgb = DL.X_test_left45
    X_right45_test_xgb = DL.X_test_right45
    X_right90_test_xgb = DL.X_test_right90
    X_left90_test_xgb = DL.X_test_left90

    # Obter os rótulos verdadeiros (ground truth). Eles são idênticos em todos os dataframes de teste.
    y_true_final = DL.y_test_frontal
    print(f"Dados de teste prontos. Shape de y_true_final: {y_true_final.shape}")
    f1_scores_frontal_xgb, pipeline_xgb_final_frontal = XGB_Frontal.train()
    f1_scores_left45_xgb, pipeline_xgb_final_left45 = XGB_Left45.train()
    f1_scores_right45_xgb, pipeline_xgb_final_right45 = XGB_Right45.train()
    f1_scores_right90_xgb, pipeline_xgb_final_right90 = XGB_Right90.train()
    f1_scores_left90_xgb, pipeline_xgb_final_left90 = XGB_Left90.train()

    total_f1 = f1_scores_frontal_xgb + f1_scores_left45_xgb + f1_scores_right45_xgb + f1_scores_right90_xgb + f1_scores_left90_xgb


    f1_sick_frontal = f1_scores_frontal_xgb.mean()/total_f1
    f1_sick_left45 = f1_scores_left45_xgb.mean()/total_f1
    f1_sick_right45 = f1_scores_right45_xgb.mean()/total_f1
    f1_sick_right90 = f1_scores_right90_xgb.mean()/total_f1
    f1_sick_left90 = f1_scores_left90_xgb.mean()/total_f1



    # Podemos criar um peso combinado, por exemplo, a média simples do recall e f1
    weight_frontal = (f1_sick_frontal)
    weight_left45 = (f1_sick_left45)
    weight_right45 = (f1_sick_right45)
    weight_left90 = (f1_sick_left90)
    weight_right90 = (f1_sick_right90)

    # Normalizar os pesos combinados para que somem 1
    total_combined_weight = weight_frontal + weight_left45 + weight_right45 + weight_left90 + weight_right90
    weight_frontal = weight_frontal / total_combined_weight
    weight_left45 = weight_left45 / total_combined_weight
    weight_right45 = weight_right45 / total_combined_weight
    weight_left90 = weight_left90 / total_combined_weight
    weight_right90 = weight_right90 / total_combined_weight

    sum_weights = weight_frontal + weight_left45 + weight_right45
    print("sum_weights", total_combined_weight)

    y_true_val = DL.df_val_frontal_comum['label'].values

    # Obter as probabilidades de cada modelo especialista NO CONJUNTO DE VALIDAÇÃO
    probs_frontal_val = pipeline_xgb_final_frontal.predict_proba(X_frontal_val_xgb)
    probs_left45_val  = pipeline_xgb_final_left45.predict_proba(X_left45_val_xgb)
    probs_right45_val = pipeline_xgb_final_right45.predict_proba(X_right45_val_xgb)
    probs_right90_val = pipeline_xgb_final_right90.predict_proba(X_right90_val_xgb)
    probs_left90_val  = pipeline_xgb_final_left90.predict_proba(X_left90_val_xgb)

    # Calcular a média ponderada das probabilidades para o CONJUNTO DE VALIDAÇÃO
    # (O cálculo dos pesos 'weight_...' deve ocorrer antes deste bloco)
    avg_probs_val = (probs_frontal_val * weight_frontal +
                     probs_left45_val  * weight_left45 +
                     probs_right45_val * weight_right45 +
                     probs_right90_val * weight_right90 +
                     probs_left90_val  * weight_left90)

    # Definir um intervalo de thresholds para testar
    thresholds = np.arange(0.01, 1.0, 0.01)
    f1_scores = []



    # Testar cada threshold
    for thresh in thresholds:
        # Aplicar o threshold para obter as previsões
        y_pred_val = (avg_probs_val[:, 1] >= thresh).astype(int)
        # Calcular e armazenar o F1-Score para a classe "sick" (pos_label=1)
        f1 = f1_score(y_true_val, y_pred_val, pos_label=1)
        f1_scores.append(f1)

    f1_scores_threshold = list(zip(thresholds, f1_scores))
    f1_scores_threshold_sorted = sorted(f1_scores_threshold, key=lambda x: x[1], reverse=True)
    print(f1_scores_threshold_sorted)


    # Encontrar o melhor threshold
    best_threshold_index = np.argmax(f1_scores)
    best_threshold = thresholds[best_threshold_index]
    best_f1_score = f1_scores[best_threshold_index]

    print(f"Melhor threshold encontrado: {best_threshold:.4f}")
    print(f"F1-Score (Sick) correspondente no conjunto de validação: {best_f1_score:.4f}")

    # Plotar a relação entre threshold e F1-score (Opcional, mas útil)
    plt.figure(figsize=(10, 6))
    plt.plot(thresholds, f1_scores, marker='.')
    plt.scatter(best_threshold, best_f1_score, marker='o', color='red', label=f'Melhor Threshold ({best_threshold:.2f})')
    plt.title('F1-Score da Classe "Sick" vs. Limiar de Decisão (no Conjunto de Validação)')
    plt.xlabel("Limiar de Decisão (Threshold)")
    plt.ylabel('F1-Score (Sick)')
    plt.grid(True)
    plt.legend()
    plt.show()


    # --- PASSO 3: OBTER AS PROBABILIDADES DE CADA MODELO ---
    print("\nObtendo probabilidades de cada modelo no conjunto de teste...")




    # Usar .predict_proba() para obter a confiança de cada modelo
    # Use the PCA-transformed test data for prediction
    probs_frontal = pipeline_xgb_final_frontal.predict_proba(X_frontal_test_xgb)
    probs_left45  = pipeline_xgb_final_left45.predict_proba(X_left45_test_xgb)
    probs_right45 = pipeline_xgb_final_right45.predict_proba(X_right45_test_xgb)
    probs_right90 = pipeline_xgb_final_right90.predict_proba(X_right90_test_xgb)
    probs_left90  = pipeline_xgb_final_left90.predict_proba(X_left90_test_xgb)
    print(f"Shape das probabilidades (ex: frontal): {probs_frontal.shape}")


    # --- PASSO 4: IMPLEMENTAR O SOFT VOTING (MÉDIA DAS PROBABILIDADES) ---

    print("Pesos: ", weight_frontal, weight_left45, weight_right45)
    print("\nCombinando as previsões com Soft Voting...")

    # Calcular a média das probabilidades previstas pelos três modelos
    avg_probs = (probs_frontal * weight_frontal +
                 probs_left45  * weight_left45 +
                 probs_right45 * weight_right45 +
                 probs_right90 * weight_right90 +
                 probs_left90  * weight_left90)




    # --- PASSO 5: OBTER A PREVISÃO FINAL DO COMITÊ ---
    print("Gerando a previsão final do comitê...")

    # A previsão final é a classe com a maior probabilidade média
    y_pred_committee = np.argmax(avg_probs, axis=1)

    custom_threshold = best_threshold

    y_pred_custom_threshold = (avg_probs[:, 1] >= custom_threshold).astype(int)
    print("\nProbabilities and Predicted Labels for each patient:")
    for i in range(len(y_true_final)):
        print(f"Patient {i+1}: Probabilities (Healthy, Sick) = {avg_probs[i]}, Predicted Label = {y_pred_custom_threshold[i]}")


    # --- PASSO 6: AVALIAR O DESEMPENHO FINAL DO COMITÊ ---
    print("\n--- AVALIAÇÃO FINAL DO COMITÊ NO CONJUNTO DE TESTE ---")

    # 1. Acurácia
    accuracy_committee = accuracy_score(y_true_final, y_pred_custom_threshold)
    print(f"\nAcurácia Final do Comitê (Soft Voting): {accuracy_committee:.4f}\n")

    # 2. Relatório de Classificação Completo (Precisão, Recall, F1-Score)
    print("Relatório de Classificação do Comitê:")
    # Assumindo que 0='Healthy' e 1='Sick'
    print(classification_report(y_true_final, y_pred_custom_threshold, target_names=['Healthy (0)', 'Sick (1)']))

    report_dict = classification_report(y_true_final, y_pred_custom_threshold,
                                        target_names=['Healthy (0)', 'Sick (1)'],
                                        output_dict=True)

    # Converta o dicionário para um DataFrame do Pandas
    report_df = pd.DataFrame(report_dict).transpose()

    # Defina o nome do arquivo Excel
    excel_filename = f'comite-XGB-{MODELO_PARA_USAR}.xlsx'

    output_dir = 'output'

    full_path = os.path.join(output_dir, excel_filename)

    # 5. Salve o DataFrame usando o caminho completo
    report_df.to_excel(full_path)

    print(f"\n✅ Relatório de classificação salvo com sucesso em: {excel_filename}")

    f1_scores_ponderacao = {
        'f1_frontal': f1_scores_frontal_xgb,
        'f1_left45': f1_scores_left45_xgb,
        'f1_right45': f1_scores_right45_xgb,
        'f1_right90': f1_scores_right90_xgb,
        'f1_left90': f1_scores_left90_xgb
    }

    # 2. Definir o nome do arquivo e o caminho (no mesmo diretório dos resultados)
    f1_filename = f'f1_scores_ponderacao-XGB-{MODELO_PARA_USAR}.json'
    f1_full_path = os.path.join(output_dir, f1_filename)
    # 3. Salvar o dicionário como um arquivo JSON
    try:
        with open(f1_full_path, 'w') as f:
            json.dump(f1_scores_ponderacao, f, indent=4)
        print(f"✅ F1-scores de ponderação salvos com sucesso em: {f1_full_path}")
    except Exception as e:
        print(f"Erro ao salvar os F1-scores: {e}")

    # 3. Matriz de Confusão
    print("Matriz de Confusão do Comitê:")
    cm = confusion_matrix(y_true_final, y_pred_custom_threshold)
    print(cm)
    cm_filename = f'CM-comite-XGB-{MODELO_PARA_USAR}.png'
    cm_full_path = os.path.join(output_dir, cm_filename)
    # 4. Visualização da Matriz de Confusão
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Healthy (0)', 'Sick (1)'],
                yticklabels=['Healthy (0)', 'Sick (1)'])
    plt.xlabel('Rótulo Previsto')
    plt.ylabel('Rótulo Verdadeiro')
    plt.title('Matriz de Confusão do Comitê Final (Soft Voting)')
    plt.savefig(cm_full_path)
    save_dir = 'output'
    os.makedirs(save_dir, exist_ok=True)  # Cria o diretório se não existir

    # Dicionário com os modelos do comitê
    committee_models = {
        'XGB_Frontal': pipeline_xgb_final_frontal,
        'XGB_Left45': pipeline_xgb_final_left45,
        'XGB_Right45': pipeline_xgb_final_right45,
        'XGB_Right90': pipeline_xgb_final_right90,
        'XGB_Left90': pipeline_xgb_final_left90,
    }


    # Salvar cada modelo em um arquivo .pkl com MODELO_PARA_USAR no nome
    for model_name, model in committee_models.items():
        file_path = os.path.join(save_dir, f'{model_name}_{MODELO_PARA_USAR}.pkl')
        try:
            with open(file_path, 'wb') as f:
                pickle.dump(model, f)
            print(f"Modelo '{model_name}' salvo com sucesso em: {file_path}")
        except Exception as e:
            print(f"Erro ao salvar o modelo '{model_name}': {e}")
