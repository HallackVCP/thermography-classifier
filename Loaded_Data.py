import Data_Load as DL

X_train_frontal, y_train_frontal = None, None
X_train_left45, y_train_left45 = None, None
X_train_right45, y_train_right45 = None, None
X_train_left90, y_train_left90 = None, None
X_train_right90, y_train_right90 = None, None

X_test_frontal, y_test_frontal = None, None
X_test_left45, y_test_left45 = None, None
X_test_right45, y_test_right45 = None, None
X_test_left90, y_test_left90 = None, None
X_test_right90, y_test_right90 = None, None

X_val_frontal, y_val_frontal = None, None
X_val_left45, y_val_left45 = None, None
X_val_right45, y_val_right45 = None, None
X_val_left90, y_val_left90 = None, None
X_val_right90, y_val_right90 = None, None

# Adicionamos os DataFrames também, caso sejam necessários em algum ponto
df_val_frontal_comum = None

groups_train_frontal = None
groups_train_left45 = None
groups_train_right45 = None
groups_train_left90 = None
groups_train_right90 = None

def initialize_data(data):
    """
    Inicializa todas as variáveis de dados globais com os valores carregados.
    'data' é a tupla retornada por Data_Load.load_data().
    """
    print("Inicializando os dados carregados...")
    global X_train_frontal, y_train_frontal, X_train_left45, y_train_left45, X_train_right45, y_train_right45
    global X_train_left90, y_train_left90, X_train_right90, y_train_right90
    global X_test_frontal, y_test_frontal, X_test_left45, y_test_left45, X_test_right45, y_test_right45
    global X_test_left90, y_test_left90, X_test_right90, y_test_right90
    global X_val_frontal, y_val_frontal, X_val_left45, y_val_left45, X_val_right45, y_val_right45
    global X_val_left90, y_val_left90, X_val_right90, y_val_right90
    global df_val_frontal_comum
    global groups_train_frontal, groups_train_left45, groups_train_right45, groups_train_left90, groups_train_right90

    # Desempacotar a tupla de dados
    (X_train_frontal, y_train_frontal, X_train_left45, y_train_left45, X_train_right45, y_train_right45,
     X_train_left90, y_train_left90, X_train_right90, y_train_right90,
     X_test_frontal, y_test_frontal, X_test_left45, y_test_left45, X_test_right45, y_test_right45,
     X_test_left90, y_test_left90, X_test_right90, y_test_right90,
     X_val_frontal, y_val_frontal, X_val_left45, y_val_left45, X_val_right45, y_val_right45,
     X_val_left90, y_val_left90, X_val_right90, y_val_right90,
     df_val_frontal_comum, groups_train_frontal, groups_train_left45, groups_train_right45,
     groups_train_left90, groups_train_right90) = data
