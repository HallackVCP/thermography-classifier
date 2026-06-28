import pandas as pd
import os
from BuscarFeatures import buscar_features, get_val_ids, preparar_dados_test, preparar_dados_treinamento, preparar_dados_validacao



caminho_base_drive = ''

# Diretório onde as features processadas (.xlsx) foram salvas
features_dir = os.path.join(caminho_base_drive, 'input')


def load_data(MODELO_PARA_USAR):
    print(f"Configuração definida para carregar features do modelo: {MODELO_PARA_USAR}")

    ANGULO_PARA_CARREGAR = 'Frontal'
    print(f"--- Carregando features para o Ângulo: {ANGULO_PARA_CARREGAR} ---")
    # Carregar features para o ângulo Frontal
    df_frontal_test, df_train_frontal = buscar_features(
        modelo_para_usar=MODELO_PARA_USAR,
        angulo_para_carregar=ANGULO_PARA_CARREGAR
    )
    ANGULO_PARA_CARREGAR = 'Left45'
    print(f"--- Carregando features para o Ângulo: {ANGULO_PARA_CARREGAR} ---")
    df_left45_test, df_train_left45 = buscar_features(
        modelo_para_usar=MODELO_PARA_USAR,
        angulo_para_carregar=ANGULO_PARA_CARREGAR
    )
    ANGULO_PARA_CARREGAR = 'Right45'
    print(f"--- Carregando features para o Ângulo: {ANGULO_PARA_CARREGAR} ---")
    df_right45_test, df_train_right45 = buscar_features(
        modelo_para_usar=MODELO_PARA_USAR,
        angulo_para_carregar=ANGULO_PARA_CARREGAR
    )
    ANGULO_PARA_CARREGAR = 'Left90'
    print(f"--- Carregando features para o Ângulo: {ANGULO_PARA_CARREGAR} ---")
    df_left90_test, df_train_left90 = buscar_features(
        modelo_para_usar=MODELO_PARA_USAR,
        angulo_para_carregar=ANGULO_PARA_CARREGAR
    )
    ANGULO_PARA_CARREGAR = 'Right90'
    print(f"--- Carregando features para o Ângulo: {ANGULO_PARA_CARREGAR} ---")
    df_right90_test, df_train_right90 = buscar_features(
        modelo_para_usar=MODELO_PARA_USAR,
        angulo_para_carregar=ANGULO_PARA_CARREGAR
    )

    df_val_ids, df_test_ids = get_val_ids(df_frontal_test)

    df_test_frontal = df_frontal_test[df_frontal_test['id'].isin(df_test_ids)]
    df_frontal_val = df_frontal_test[df_frontal_test['id'].isin(df_val_ids)]
    df_test_left45 = df_left45_test[df_left45_test['id'].isin(df_test_ids)]
    df_left45_val = df_left45_test[df_left45_test['id'].isin(df_val_ids)]
    df_test_right45 = df_right45_test[df_right45_test['id'].isin(df_test_ids)]
    df_right45_val = df_right45_test[df_right45_test['id'].isin(df_val_ids)]
    df_test_left90 = df_left90_test[df_left90_test['id'].isin(df_test_ids)]
    df_left90_val = df_left90_test[df_left90_test['id'].isin(df_val_ids)]
    df_test_right90 = df_right90_test[df_right90_test['id'].isin(df_test_ids)]
    df_right90_val = df_right90_test[df_right90_test['id'].isin(df_val_ids)]
    groups_train_frontal = df_train_frontal['id'].values
    groups_train_left45 = df_train_left45['id'].values
    groups_train_right45 = df_train_right45['id'].values
    groups_train_left90 = df_train_left90['id'].values
    groups_train_right90 = df_train_right90['id'].values
    # ADICIONE ESTES PRINTS PARA DEBUGAR:
    print(f"\n--- DEBUG: Verificação dos Grupos ---")
    print(f"Tipo do objeto groups_train_frontal: {type(groups_train_frontal)}")
    print(f"Shape do groups_train_frontal: {groups_train_frontal.shape}")
    print(f"Primeiros 5 elementos: {groups_train_frontal[:5]}")
    print(f"---------------------------------------\n")

    df_test_frontal_comum, df_test_left45_comum, df_test_right45_comum, df_test_left90_comum, df_test_right90_comum = \
        preparar_dados_test(df_test_frontal, df_test_left45, df_test_right45, df_test_left90, df_test_right90)

    df_val_frontal_comum, df_val_left45_comum, df_val_right45_comum, df_val_left90_comum, df_val_right90_comum = \
        preparar_dados_validacao(df_frontal_val, df_left45_val, df_right45_val, df_left90_val, df_right90_val)


    # df_test_frontal_comum, df_test_left45_comum, df_test_right45_comum, df_test_left90_comum, df_test_right90_comum = df_test_frontal, df_test_left45, df_test_right45, df_test_left90, df_test_right90
    # df_val_frontal_comum, df_val_left45_comum, df_val_right45_comum, df_val_left90_comum, df_val_right90_comum = df_frontal_val, df_left45_val, df_right45_val, df_left90_val, df_right90_val
    X_train_frontal, y_train_frontal,X_train_left45, y_train_left45, X_train_right45, y_train_right45, X_train_left90, y_train_left90, X_train_right90, y_train_right90 = \
        preparar_dados_treinamento(df_train_frontal, df_train_left45, df_train_right45, df_train_left90, df_train_right90)



    X_test_frontal = df_test_frontal_comum.drop(columns=['id', 'label']).values
    y_test_frontal = df_test_frontal_comum['label'].values
    X_test_left45 = df_test_left45_comum.drop(columns=['id', 'label']).values
    y_test_left45 = df_test_left45_comum['label'].values
    X_test_right45 = df_test_right45_comum.drop(columns=['id', 'label']).values
    y_test_right45 = df_test_right45_comum['label'].values
    X_test_left90 = df_test_left90_comum.drop(columns=['id', 'label']).values
    y_test_left90 = df_test_left90_comum['label'].values
    X_test_right90 = df_test_right90_comum.drop(columns=['id', 'label']).values
    y_test_right90 = df_test_right90_comum['label'].values
    X_val_frontal = df_val_frontal_comum.drop(columns=['id', 'label']).values
    y_val_frontal = df_val_frontal_comum['label'].values
    X_val_left45 = df_val_left45_comum.drop(columns=['id', 'label']).values
    y_val_left45 = df_val_left45_comum['label'].values
    X_val_right45 = df_val_right45_comum.drop(columns=['id', 'label']).values
    y_val_right45 = df_val_right45_comum['label'].values
    X_val_left90 = df_val_left90_comum.drop(columns=['id', 'label']).values
    y_val_left90 = df_val_left90_comum['label'].values
    X_val_right90 = df_val_right90_comum.drop(columns=['id', 'label']).values
    y_val_right90 = df_val_right90_comum['label'].values
    # --- SALVANDO OS IDs ÚNICOS EM UM ARQUIVO EXCEL ---
    print("\nSalvando os IDs ÚNICOS de Treino, Validação e Teste em Excel...")

    # 1. Extrair os IDs de cada conjunto garantindo que não haja repetições usando .unique()
    ids_treino = df_train_frontal['id'].unique().tolist()
    ids_validacao = df_val_frontal_comum['id'].unique().tolist()
    ids_teste = df_test_frontal_comum['id'].unique().tolist()

    # 2. Descobrir o tamanho máximo entre as três listas limpas
    max_length = max(len(ids_treino), len(ids_validacao), len(ids_teste))
    print(f"QTD IDs treino: {len(ids_treino)}")
    print(f"QTD IDs teste: {len(ids_teste)}")
    print(f"QTD IDs validacao: {len(ids_validacao)}")

    # 3. Preencher listas menores com None (espaços em branco) para igualar o tamanho do DataFrame
    ids_treino.extend([None] * (max_length - len(ids_treino)))
    ids_validacao.extend([None] * (max_length - len(ids_validacao)))
    ids_teste.extend([None] * (max_length - len(ids_teste)))

    # 4. Criar um dicionário com os dados organizados
    dados_ids = {
        'IDs de Treinamento': ids_treino,
        'IDs de Validação': ids_validacao,
        'IDs de Teste': ids_teste
    }

    # 5. Criar o DataFrame e salvar no arquivo .xlsx
    df_ids = pd.DataFrame(dados_ids)

    # Define o diretório de salvamento
    output_dir = 'output'
    os.makedirs(output_dir, exist_ok=True)

    # Adicionei "Unicos" no nome do arquivo para diferenciar, se desejar
    nome_arquivo_ids = f'Conjuntos_IDs_Unicos_{MODELO_PARA_USAR}.xlsx'
    caminho_completo_ids = os.path.join(output_dir, nome_arquivo_ids)

    df_ids.to_excel(caminho_completo_ids, index=False)
    print(f"✅ IDs únicos salvos com sucesso em: {caminho_completo_ids}")


    print(f"\n--- DEBUG: Verificação dos Grupos ---")
    print(f"Tipo do objeto groups_train_frontal: {type(groups_train_frontal)}")
    print(f"Shape do groups_train_frontal: {groups_train_frontal.shape}")
    print(f"Shape do groups_train_l45: {groups_train_left45.shape}")
    print(f"Shape do groups_train_l90: {groups_train_left90.shape}")
    print(f"Shape do groups_train_r45: {groups_train_right45.shape}")
    print(f"Shape do groups_train_r90: {groups_train_right90.shape}")
    print(f"Primeiros 5 elementos: {groups_train_frontal[:5]}")
    print(f"Primeiros 5 elementos: {groups_train_left90[:5]}")
    print(f"Primeiros 5 elementos: {groups_train_right90[:5]}")
    print(f"Primeiros 5 elementos: {groups_train_left45[:5]}")
    print(f"Primeiros 5 elementos: {groups_train_right45[:5]}")
    print(f"---------------------------------------\n")
    return X_train_frontal, y_train_frontal,X_train_left45, y_train_left45, X_train_right45, y_train_right45, X_train_left90, y_train_left90, X_train_right90, y_train_right90, \
        X_test_frontal, y_test_frontal, X_test_left45, y_test_left45, X_test_right45, y_test_right45, X_test_left90, y_test_left90, X_test_right90, y_test_right90, \
        X_val_frontal, y_val_frontal, X_val_left45, y_val_left45, X_val_right45, y_val_right45, X_val_left90, y_val_left90, X_val_right90, y_val_right90, df_val_frontal_comum, \
        groups_train_frontal, groups_train_left45, groups_train_right45, groups_train_left90, groups_train_right90
