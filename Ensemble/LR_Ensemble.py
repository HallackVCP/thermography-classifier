import json

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, matthews_corrcoef, cohen_kappa_score
import seaborn as sns
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import os
import pickle
import Loaded_Data as LD
from LinearRegression import LR_Frontal, LR_Left45, LR_Right45, LR_Right90, LR_Left90
import pandas as pd
import time
from sklearn.utils import resample



def comite(MODELO_PARA_USAR):


    # --- PASSO 2: PREPARAR OS DADOS DE TESTE ---
    print("Preparando os dados de teste...")

    X_frontal_val_lr = LD.X_val_frontal
    X_left45_val_lr = LD.X_val_left45
    X_right45_val_lr = LD.X_val_right45
    X_right90_val_lr = LD.X_val_right90
    X_left90_val_lr = LD.X_val_left90

    # Criar as matrizes de features a partir dos dataframes de teste
    X_frontal_test_lr = LD.X_test_frontal
    X_left45_test_lr = LD.X_test_left45
    X_right45_test_lr = LD.X_test_right45
    X_right90_test_lr = LD.X_test_right90
    X_left90_test_lr = LD.X_test_left90

    # Obter os rótulos verdadeiros (ground truth). Eles são idênticos em todos os dataframes de teste.
    y_true_final = LD.y_test_frontal
    print(f"Dados de teste prontos. Shape de y_true_final: {y_true_final.shape}")
    print("Iniciando o treinamento dos modelos do comitê...")
    inicio_treino = time.perf_counter()

    f1_scores_frontal, pipeline_lr_final_frontal = LR_Frontal.train()
    f1_scores_left45, pipeline_lr_final_left45 = LR_Left45.train()
    f1_scores_right45, pipeline_lr_final_right45 = LR_Right45.train()
    f1_scores_right90, pipeline_lr_final_right90 = LR_Right90.train()
    f1_scores_left90, pipeline_lr_final_left90 = LR_Left90.train()
    fim_treino = time.perf_counter()
    tempo_total_treino = fim_treino - inicio_treino
    print(f"⏱️ Tempo total de treinamento do comitê: {tempo_total_treino:.4f} segundos")

    total_f1 = f1_scores_frontal + f1_scores_left45 + f1_scores_right45 + f1_scores_right90 + f1_scores_left90

    f1_sick_frontal = f1_scores_frontal/total_f1
    f1_sick_left45 = f1_scores_left45/total_f1
    f1_sick_right45 = f1_scores_right45/total_f1
    f1_sick_right90 = f1_scores_right90/total_f1
    f1_sick_left90 = f1_scores_left90/total_f1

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
    y_true_val = LD.df_val_frontal_comum['label'].values

    # Obter as probabilidades de cada modelo especialista NO CONJUNTO DE VALIDAÇÃO
    probs_frontal_val = pipeline_lr_final_frontal.predict_proba(X_frontal_val_lr)
    probs_left45_val  = pipeline_lr_final_left45.predict_proba(X_left45_val_lr)
    probs_right45_val = pipeline_lr_final_right45.predict_proba(X_right45_val_lr)
    probs_right90_val = pipeline_lr_final_right90.predict_proba(X_right90_val_lr)
    probs_left90_val  = pipeline_lr_final_left90.predict_proba(X_left90_val_lr)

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
    inicio_inferencia = time.perf_counter()




    # Usar .predict_proba() para obter a confiança de cada modelo
    # Use the PCA-transformed test data for prediction
    probs_frontal = pipeline_lr_final_frontal.predict_proba(X_frontal_test_lr)
    probs_left45 = pipeline_lr_final_left45.predict_proba(X_left45_test_lr)
    probs_right45 = pipeline_lr_final_right45.predict_proba(X_right45_test_lr)
    probs_right90 = pipeline_lr_final_right90.predict_proba(X_right90_test_lr)
    probs_left90 = pipeline_lr_final_left90.predict_proba(X_left90_test_lr)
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
    fim_inferencia = time.perf_counter()
    tempo_total_inferencia = fim_inferencia - inicio_inferencia
    tempo_por_amostra = tempo_total_inferencia / len(y_true_final)

    print(f"⏱️ Tempo total de inferência (para {len(y_true_final)} amostras): {tempo_total_inferencia:.4f} segundos")
    print(f"⏱️ Tempo médio de inferência por amostra/paciente: {tempo_por_amostra:.6f} segundos")
    print("\nProbabilities and Predicted Labels for each patient:")
    for i in range(len(y_true_final)):
        print(f"Patient {i+1}: Probabilities (Healthy, Sick) = {avg_probs[i]}, Predicted Label = {y_pred_custom_threshold[i]}")


    # --- PASSO 6: AVALIAR O DESEMPENHO FINAL DO COMITÊ ---
    print("\n--- AVALIAÇÃO FINAL DO COMITÊ NO CONJUNTO DE TESTE ---")

    # 1. Acurácia
    accuracy_committee = accuracy_score(y_true_final, y_pred_custom_threshold)
    print(f"\nAcurácia Final do Comitê (Soft Voting): {accuracy_committee:.4f}\n")
    mcc_committee = matthews_corrcoef(y_true_final, y_pred_custom_threshold)
    kappa_committee = cohen_kappa_score(y_true_final, y_pred_custom_threshold)
    print(f"Coeficiente de Correlação de Matthews (MCC): {mcc_committee:.4f}")
    print(f"Índice Kappa (Cohen's Kappa): {kappa_committee:.4f}\n")

    # 2. Relatório de Classificação Completo (Precisão, Recall, F1-Score)
    print("Relatório de Classificação do Comitê:")
    # Assumindo que 0='Healthy' e 1='Sick'
    print(classification_report(y_true_final, y_pred_custom_threshold, target_names=['Healthy (0)', 'Sick (1)']))
    print("Relatório de Classificação do Comitê:")

    report_dict = classification_report(y_true_final, y_pred_custom_threshold,
                                        target_names=['Healthy (0)', 'Sick (1)'],
                                        output_dict=True)


    report_dict['mcc'] = {'precision': mcc_committee, 'recall': mcc_committee, 'f1-score': mcc_committee, 'support': len(y_true_final)}
    report_dict['kappa'] = {'precision': kappa_committee, 'recall': kappa_committee, 'f1-score': kappa_committee, 'support': len(y_true_final)}
    # Converta o dicionário para um DataFrame do Pandas
    report_df = pd.DataFrame(report_dict).transpose()

    # =====================================================================
    # --- NOVO BLOCO: BOOTSTRAPPING PARA INTERVALOS DE CONFIANÇA (IC 95%) ---
    # =====================================================================
    print("\nCalculando Intervalos de Confiança via Bootstrapping (1000 iterações)...")
    n_bootstraps = 1000
    bootstrapped_f1 = []
    bootstrapped_mcc = []
    bootstrapped_kappa = []

    y_true_array = np.array(y_true_final)
    y_pred_array = np.array(y_pred_custom_threshold)

    for i in range(n_bootstraps):
        indices = resample(np.arange(len(y_true_array)), replace=True, random_state=i)

        y_true_b = y_true_array[indices]
        y_pred_b = y_pred_array[indices]

        # Ignora se o sorteio não contiver as duas classes
        if len(np.unique(y_true_b)) < 2:
            continue

        bootstrapped_f1.append(f1_score(y_true_b, y_pred_b, pos_label=1))
        bootstrapped_mcc.append(matthews_corrcoef(y_true_b, y_pred_b))
        bootstrapped_kappa.append(cohen_kappa_score(y_true_b, y_pred_b))

    # Cálculo dos limites do IC 95%
    ic_f1 = (np.percentile(bootstrapped_f1, 2.5), np.percentile(bootstrapped_f1, 97.5))
    ic_mcc = (np.percentile(bootstrapped_mcc, 2.5), np.percentile(bootstrapped_mcc, 97.5))
    ic_kappa = (np.percentile(bootstrapped_kappa, 2.5), np.percentile(bootstrapped_kappa, 97.5))

    # Adicionando colunas vazias ao DataFrame original para os intervalos
    report_df['CI_95_Lower'] = np.nan
    report_df['CI_95_Upper'] = np.nan

    # Inserindo os valores do IC nas linhas correspondentes
    report_df.loc['Sick (1)', 'CI_95_Lower'] = ic_f1[0]
    report_df.loc['Sick (1)', 'CI_95_Upper'] = ic_f1[1]

    report_df.loc['mcc', 'CI_95_Lower'] = ic_mcc[0]
    report_df.loc['mcc', 'CI_95_Upper'] = ic_mcc[1]

    report_df.loc['kappa', 'CI_95_Lower'] = ic_kappa[0]
    report_df.loc['kappa', 'CI_95_Upper'] = ic_kappa[1]

    print(f"F1-Score Sick IC: [{ic_f1[0]:.4f} - {ic_f1[1]:.4f}]")
    print(f"MCC IC:           [{ic_mcc[0]:.4f} - {ic_mcc[1]:.4f}]")
    print(f"Kappa IC:         [{ic_kappa[0]:.4f} - {ic_kappa[1]:.4f}]\n")
    # =====================================================================

    # Defina o nome do arquivo Excel
    excel_filename = f'comite-LR-{MODELO_PARA_USAR}.xlsx'

    output_dir = 'output'

    full_path = os.path.join(output_dir, excel_filename)

    # 5. Salve o DataFrame usando o caminho completo
    report_df.to_excel(full_path)

    print(f"\n✅ Relatório de classificação salvo com sucesso em: {excel_filename}")

    f1_scores_ponderacao = {
        'f1_frontal': f1_scores_frontal,
        'f1_left45': f1_scores_left45,
        'f1_right45': f1_scores_right45,
        'f1_right90': f1_scores_right90,
        'f1_left90': f1_scores_left90
    }

    # 2. Definir o nome do arquivo e o caminho (no mesmo diretório dos resultados)
    f1_filename = f'f1_scores_ponderacao-LR-{MODELO_PARA_USAR}.json'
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

    cm_filename = f'CM-comite-LR-{MODELO_PARA_USAR}.svg'
    cm_full_path = os.path.join(output_dir, cm_filename)

    # 4. Visualização da Matriz de Confusão
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Healthy (0)', 'Sick (1)'],
                yticklabels=['Healthy (0)', 'Sick (1)'])
    plt.xlabel('Rótulo Previsto')
    plt.ylabel('Rótulo Verdadeiro')
    plt.title('Matriz de Confusão do Comitê Final (Soft Voting)')
    plt.savefig(cm_full_path, format="svg", bbox_inches="tight", transparent=True)
    plt.show()
    save_dir = output_dir + 'output'
    os.makedirs(save_dir, exist_ok=True)  # Cria o diretório se não existir

    # Dicionário com os modelos do comitê
    committee_models = {
        'LogisticRegression_Frontal': pipeline_lr_final_frontal,
        'LogisticRegression_Left45': pipeline_lr_final_left45,
        'LogisticRegression_Right45': pipeline_lr_final_right45,
        'LogisticRegression_Right90': pipeline_lr_final_right90,
        'LogisticRegression_Left90': pipeline_lr_final_left90,
    }

    print("\nSalvando as métricas de tempo em Excel...")

    # 1. Organizar os tempos em um dicionário do Pandas
    dados_tempos = {
        'Métrica de Desempenho': [
            'Tempo Total de Treinamento (s)',
            'Tempo Total de Inferência (s)',
            'Tempo Médio de Inferência por Amostra (s)',
            'Total de Amostras Avaliadas no Teste'
        ],
        'Valor': [
            tempo_total_treino,
            tempo_total_inferencia,
            tempo_por_amostra,
            len(y_true_final)
        ]
    }

    # 2. Criar o DataFrame
    df_tempos = pd.DataFrame(dados_tempos)

    # 3. Definir o nome do arquivo com a variável de ambiente solicitada
    excel_tempos_filename = f'Tempo - Comite-LR-{MODELO_PARA_USAR}.xlsx'

    # Manter a estrutura de pastas que você já usava (output_dir)
    tempos_full_path = os.path.join(output_dir, excel_tempos_filename)

    # 4. Exportar para Excel (.xlsx) removendo a coluna de índice lateral
    df_tempos.to_excel(tempos_full_path, index=False)

    print(f"✅ Tempos de execução salvos com sucesso em: {excel_tempos_filename}")


    # Salvar cada modelo em um arquivo .pkl com MODELO_PARA_USAR no nome
    for model_name, model in committee_models.items():
        file_path = os.path.join(save_dir, f'{model_name}_{MODELO_PARA_USAR}.pkl')
        try:
            with open(file_path, 'wb') as f:
                pickle.dump(model, f)
            print(f"Modelo '{model_name}' salvo com sucesso em: {file_path}")
        except Exception as e:
            print(f"Erro ao salvar o modelo '{model_name}': {e}")
