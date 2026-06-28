import pandas as pd
import os
from sklearn.model_selection import train_test_split

caminho_base_drive = ''

def buscar_features(modelo_para_usar, angulo_para_carregar):
    # Diretório onde as features processadas (.xlsx) foram salvas
    features_dir = os.path.join(caminho_base_drive, 'input')
    print(f"--- Carregando features para o Ângulo: {angulo_para_carregar} ---")

    train_features_path = os.path.join(features_dir, f"{modelo_para_usar}_{angulo_para_carregar}_train_features.csv")
    test_features_path = os.path.join(features_dir, f"{modelo_para_usar}_{angulo_para_carregar}_test_features.csv")

    try:
        df_train = pd.read_csv(train_features_path)
        df_test = pd.read_csv(test_features_path)
        return df_test, df_train
    except FileNotFoundError:
        print(f"ERRO: Arquivos para o ângulo '{angulo_para_carregar}' não encontrados.")

    # train_features_path = os.path.join(features_dir, f"{modelo_para_usar}_{angulo_para_carregar}_train_features.xlsx")
    # test_features_path = os.path.join(features_dir, f"{modelo_para_usar}_{angulo_para_carregar}_test_features.xlsx")

    try:
        df_train = pd.read_excel(train_features_path)
        df_test = pd.read_excel(test_features_path)
        return df_test, df_train
    except FileNotFoundError:
        print(f"ERRO: Arquivos para o ângulo '{angulo_para_carregar}' não encontrados.")




def get_val_ids(df_frontal_test):
    df_test_frontal, df_frontal_val = train_test_split(df_frontal_test, test_size=0.5, random_state=42)
    df_val_ids = df_frontal_val['id']
    ids_validacao = df_frontal_val['id'].unique().tolist()
    df_test_ids = df_test_frontal['id']
    ids_teste = df_test_frontal['id'].unique().tolist()
    print(f"QTD IDs teste: {len(ids_teste)}")
    print(f"QTD IDs validacao: {len(ids_validacao)}")
    return df_val_ids, df_test_ids





def preparar_dados_treinamento(df_frontal, df_left45, df_right45, df_left90, df_right90):
    X_train_frontal = df_frontal.drop(columns=['id', 'label']).values
    y_train_frontal = df_frontal['label'].values
    print(f"Shape do X_train_frontal: {X_train_frontal.shape}, Shape do y_train_frontal: {y_train_frontal.shape}")
    X_train_left45 = df_left45.drop(columns=['id', 'label']).values
    y_train_left45 = df_left45['label'].values
    print(f"Shape do X_train_left45: {X_train_left45.shape}, Shape do y_train_left45: {y_train_left45.shape}")
    X_train_right45 = df_right45.drop(columns=['id', 'label']).values
    y_train_right45 = df_right45['label'].values
    print(f"Shape do X_train_right45: {X_train_right45.shape}, Shape do y_train_right45: {y_train_right45.shape}")
    X_train_left90 = df_left90.drop(columns=['id', 'label']).values
    y_train_left90 = df_left90['label'].values
    print(f"Shape do X_train_left90: {X_train_left90.shape}, Shape do y_train_left90: {y_train_left90.shape}")
    X_train_right90 = df_right90.drop(columns=['id', 'label']).values
    y_train_right90 = df_right90['label'].values
    print(f"Shape do X_train_right90: {X_train_right90.shape}, Shape do y_train_right90: {y_train_right90.shape}")
    return (X_train_frontal, y_train_frontal,X_train_left45, y_train_left45, X_train_right45, y_train_right45,
            X_train_left90, y_train_left90, X_train_right90, y_train_right90)
    

def preparar_dados_test(df_test_frontal, df_test_left45, df_test_right45, df_test_left90, df_test_right90):

    ANGULOS_DO_COMITE = ['Frontal', 'Left45', 'Right45', 'Left90', 'Right90']
    print(f"Preparando dados de teste para o comitê com os ângulos: {ANGULOS_DO_COMITE}")

    # Dicionário para facilitar o acesso aos dataframes de teste já carregados
    dataframes_de_teste = {
        'Frontal': df_test_frontal,
        'Left45': df_test_left45,
        'Right45': df_test_right45,
        'Left90': df_test_left90,
        'Right90': df_test_right90
    }


    # --- 2. Encontrar os IDs dos pacientes em comum em todos os ângulos do comitê ---
    try:
        # Pega o conjunto de IDs do primeiro ângulo como referência inicial
        ids_comuns_test = set(dataframes_de_teste[ANGULOS_DO_COMITE[0]]['id'])

        # Faz a interseção com os IDs dos outros ângulos do comitê para encontrar os IDs comuns a TODOS
        for angulo in ANGULOS_DO_COMITE[1:]:
            ids_do_angulo_atual = set(dataframes_de_teste[angulo]['id'])
            ids_comuns_test.intersection_update(ids_do_angulo_atual)

        ids_comuns_test = sorted(list(ids_comuns_test)) # Converte para lista ordenada

        print(f"\nNúmero de pacientes no teste com TODOS os ângulos do comitê: {len(ids_comuns_test)}")

        # --- 3. Filtrar e redefinir os dataframes de teste para conter apenas os pacientes em comum ---
        # Isso sincroniza todos os dataframes.

        # Filtra o dataframe Frontal
        df_test_frontal_comum = dataframes_de_teste['Frontal'][dataframes_de_teste['Frontal']['id'].isin(ids_comuns_test)].sort_values(by='id').reset_index(drop=True)
        print(f"Shape do df_test_frontal_comum: {df_test_frontal_comum.shape}")

        # Filtra o dataframe Left45
        df_test_left45_comum = dataframes_de_teste['Left45'][dataframes_de_teste['Left45']['id'].isin(ids_comuns_test)].sort_values(by='id').reset_index(drop=True)
        print(f"Shape do df_test_left45_comum: {df_test_left45_comum.shape}")

        # Filtra o dataframe Right45
        df_test_right45_comum = dataframes_de_teste['Right45'][dataframes_de_teste['Right45']['id'].isin(ids_comuns_test)].sort_values(by='id').reset_index(drop=True)
        print(f"Shape do df_test_right45_comum: {df_test_right45_comum.shape}")

        df_test_left90_comum = dataframes_de_teste['Left90'][dataframes_de_teste['Left90']['id'].isin(ids_comuns_test)].sort_values(by='id').reset_index(drop=True)
        print(f"Shape do df_test_left90_comum: {df_test_left90_comum.shape}")

        df_test_right90_comum = dataframes_de_teste['Right90'][dataframes_de_teste['Right90']['id'].isin(ids_comuns_test)].sort_values(by='id').reset_index(drop=True)
        print(f"Shape do df_test_right90_comum: {df_test_right90_comum.shape}")


        print("Dataframes de teste filtrados e sincronizados com sucesso.")
        return df_test_frontal_comum, df_test_left45_comum, df_test_right45_comum, df_test_left90_comum, df_test_right90_comum



    except (NameError, KeyError) as e:
        print("\nERRO: Verifique se os dataframes de teste individuais (ex: df_test_frontal) foram carregados corretamente nas células anteriores.")
        print(f"Detalhe do erro: {e}")





def preparar_dados_validacao(df_frontal_val, df_left45_val, df_right45_val, df_left90_val, df_right90_val):
    dataframes_de_validacao = {
        'Frontal': df_frontal_val,
        'Left45': df_left45_val,
        'Right45': df_right45_val,
        'Left90': df_left90_val,
        'Right90': df_right90_val
    }
    ANGULOS_DO_COMITE = ['Frontal', 'Left45', 'Right45', 'Left90', 'Right90']
    print(f"Preparando dados de teste para o comitê com os ângulos: {ANGULOS_DO_COMITE}")
    try:
        # Pega o conjunto de IDs do primeiro ângulo como referência inicial
        ids_comuns_val = set(dataframes_de_validacao[ANGULOS_DO_COMITE[0]]['id'])

        # Faz a interseção com os IDs dos outros ângulos do comitê para encontrar os IDs comuns a TODOS
        for angulo in ANGULOS_DO_COMITE[1:]:
            ids_do_angulo_atual = set(dataframes_de_validacao[angulo]['id'])
            ids_comuns_val.intersection_update(ids_do_angulo_atual)

        ids_comuns_val = sorted(list(ids_comuns_val)) # Converte para lista ordenada

        print(f"\nNúmero de pacientes no teste com TODOS os ângulos do comitê: {len(ids_comuns_val)}")

        # --- 3. Filtrar e redefinir os dataframes de teste para conter apenas os pacientes em comum ---
        # Isso sincroniza todos os dataframes.

        # Filtra o dataframe Frontal
        df_val_frontal_comum = dataframes_de_validacao['Frontal'][dataframes_de_validacao['Frontal']['id'].isin(ids_comuns_val)].sort_values(by='id').reset_index(drop=True)

        # Filtra o dataframe Left45
        df_val_left45_comum = dataframes_de_validacao['Left45'][dataframes_de_validacao['Left45']['id'].isin(ids_comuns_val)].sort_values(by='id').reset_index(drop=True)

        # Filtra o dataframe Right45
        df_val_right45_comum = dataframes_de_validacao['Right45'][dataframes_de_validacao['Right45']['id'].isin(ids_comuns_val)].sort_values(by='id').reset_index(drop=True)

        df_val_left90_comum = dataframes_de_validacao['Left90'][dataframes_de_validacao['Left90']['id'].isin(ids_comuns_val)].sort_values(by='id').reset_index(drop=True)

        df_val_right90_comum = dataframes_de_validacao['Right90'][dataframes_de_validacao['Right90']['id'].isin(ids_comuns_val)].sort_values(by='id').reset_index(drop=True)


        print("Dataframes de validacao filtrados e sincronizados com sucesso.")

        return df_val_frontal_comum, df_val_left45_comum, df_val_right45_comum, df_val_left90_comum, df_val_right90_comum

    except (NameError, KeyError) as e:
        print("\nERRO: Verifique se os dataframes de teste individuais (ex: df_test_frontal) foram carregados corretamente nas células anteriores.")
        print(f"Detalhe do erro: {e}")
