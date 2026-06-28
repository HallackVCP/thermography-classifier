from Ensemble import LR_Ensemble, RF_Ensemble, XGB_Ensemble, SVM_Ensemble
import Data_Load, Loaded_Data

all_base_models_names = [
    "VGG16",
    "MobileNet",
    "DenseNet121",
    "DenseNet169",
    "DenseNet201",
    "ResNet50V2",
    "ResNet101V2",
    "ResNet152V2"
]

for model in all_base_models_names:
    print(f"--- Iniciando o comitê para o modelo base: {model} ---")

    print("Carregando e inicializando os dados...")
    all_data = Data_Load.load_data(model)

    Loaded_Data.initialize_data(all_data)
    print("Dados carregados e prontos para uso.")

    LR_Ensemble.comite(model)

    # # COMITE RF
    RF_Ensemble.comite(model)

    # COMITE SVM
    SVM_Ensemble.comite(model)
    #
    # # COMITE XGBoost
    XGB_Ensemble.comite(model)


