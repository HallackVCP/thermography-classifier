
import optuna
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_validate, cross_val_score
from sklearn.metrics import make_scorer, accuracy_score, precision_score, recall_score, f1_score, classification_report # Import classification_report
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold
from sklearn.decomposition import PCA
from sklearn.calibration import CalibratedClassifierCV
import FeatureSelection as FS
import Loaded_Data as DL


# Definir o nome do feature extractor a ser utilizado
selected_model_name = 'feature_extractor_ResNet50V2' # Altere se necessário



# X_right45_train = df_right45_train_val.drop(columns=['caminho', 'label', 'id']).values
# y_right45_train = df_right45_train_val['label'].values


n_splits = 10 # Número de folds para Optuna e avaliação final

# Inicializar KFold
kf = kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

# Definir as métricas de avaliação (as mesmas usadas na célula de LR)
scoring = {
    'accuracy': make_scorer(accuracy_score),
    'precision_healthy': make_scorer(precision_score, pos_label=0),
    'recall_healthy': make_scorer(recall_score, pos_label=0),
    'f1_healthy': make_scorer(f1_score, pos_label=0),
    'precision_sick': make_scorer(precision_score, pos_label=1),
    'recall_sick': make_scorer(recall_score, pos_label=1),
    'f1_sick': make_scorer(f1_score, pos_label=1),
    'f1_macro': make_scorer(f1_score, average='macro')
}

print("\nIniciando otimização de hiperparâmetros com Optuna para Random Forest...")

def objective_cv(trial):
    X_train_right45_rf = DL.X_train_right45
    X_test_right45_rf = DL.X_test_right45
    y_train_right45_rf = DL.y_train_right45
    y_test_right45_rf = DL.y_test_right45

    print(f"\nUsando dados right45 para otimização Random Forest: {selected_model_name}")
    print(f"Shape das features: {X_train_right45_rf.shape}")
    print(f"Shape dos labels: {y_train_right45_rf.shape}")

    # X_right45_test = df_right45_test.drop(columns=['caminho', 'label', 'id']).values
    # y_right45_test = df_right45_test['label'].values

    print(f"\nUsando dados right45 para otimização Random Forest: {selected_model_name}")
    print(f"Shape das features: {X_test_right45_rf.shape}")
    print(f"Shape dos labels: {y_test_right45_rf.shape}")
    n_estimators = trial.suggest_int('n_estimators', 50, 500)
    max_depth = trial.suggest_int('max_depth', 3, 30)
    min_samples_split = trial.suggest_int('min_samples_split', 2, 20)
    min_samples_leaf = trial.suggest_int('min_samples_leaf', 1, 10)
    # Calculate the minimum number of samples in the cross-validation folds
    min_samples_in_fold = np.min([len(train_index) for train_index, test_index in kf.split(X_train_right45_rf, y_train_right45_rf)])

    # Suggest pca_n_components with an upper bound based on the minimum number of samples in a fold
    # It should also be less than the number of features
    max_pca_components = min(min_samples_in_fold, X_train_right45_rf.shape[1]) # Ensure n_components <= n_samples and n_components <= n_features

    # Ensure the lower bound for pca_n_components is valid (at least 1)
    pca_n_components = trial.suggest_int('pca_n_components', 1, max_pca_components)

    model_rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        random_state=42,
        n_jobs=-1
    )


    # Crie o pipeline DENTRO da função objective para cada trial
    smote = SMOTE(random_state=42)
    pipeline_rf_trial = Pipeline([
        # ('smote', smote),
        ('pca', PCA(n_components=pca_n_components)),
        ('random_forest', model_rf)
    ])


    # Use o pipeline para a validação cruzada no Optuna
    # Usamos X_right45 e y_right45 aqui, pois o pipeline se encarrega do SMOTE
    score = cross_val_score(pipeline_rf_trial, X_train_right45_rf, y_train_right45_rf, cv=kf, scoring='f1', n_jobs=-1)

    return score.mean()

def train():

    X_train_right45_rf = DL.X_train_right45
    X_test_right45_rf = DL.X_test_right45
    y_train_right45_rf = DL.y_train_right45
    y_test_right45_rf = DL.y_test_right45

    print(f"\nUsando dados right45 para otimização Random Forest: {selected_model_name}")
    print(f"Shape das features: {X_train_right45_rf.shape}")
    print(f"Shape dos labels: {y_train_right45_rf.shape}")

    # X_right45_test = df_right45_test.drop(columns=['caminho', 'label', 'id']).values
    # y_right45_test = df_right45_test['label'].values

    print(f"\nUsando dados right45 para otimização Random Forest: {selected_model_name}")
    print(f"Shape das features: {X_test_right45_rf.shape}")
    print(f"Shape dos labels: {y_test_right45_rf.shape}")
    # Crie e execute o estudo Optuna
    study = optuna.create_study(direction='maximize')
    study.optimize(objective_cv, n_trials=50) # Ajuste o número de trials se necessário

    print("\nOtimização Optuna finalizada para Random Forest.")
    print(f"Número de trials finalizados: {len(study.trials)}")
    print("Melhor trial:")
    trial = study.best_trial

    print(f"  Valor (F1-macro médio): {trial.value:.4f}")
    print("  Parâmetros: ")
    for key, value in trial.params.items():
        print(f"    {key}: {value}")


    print("\nAvaliando modelo Random Forest com melhores hiperparâmetros usando validação cruzada (com SMOTE no Pipeline)...")

    best_params = study.best_trial.params

    # Inicialize o modelo final com os melhores hiperparâmetros
    final_model_rf_right45 = RandomForestClassifier(
        n_estimators=best_params['n_estimators'],
        max_depth=best_params['max_depth'],
        min_samples_split=best_params['min_samples_split'],
        min_samples_leaf=best_params['min_samples_leaf'],
        random_state=42,
        n_jobs=-1
    )
    final_calibrated_model_rf_right45 = CalibratedClassifierCV(final_model_rf_right45, method='isotonic', cv=5)

    # Crie o pipeline final com SMOTE e o modelo RF com os melhores params
    smote_final = SMOTE(random_state=42)
    pipeline_rf_final_right45 = Pipeline([
        # ('smote', smote_final),
        ('pca', PCA(n_components=best_params['pca_n_components'])),
        ('random_forest', final_calibrated_model_rf_right45)
    ])

    # n_components_right45_rf = best_params['pca_n_components']


    # Realizar a validação cruzada no pipeline final
    cv_results_final_rf_right45 = cross_validate(pipeline_rf_final_right45, X_train_right45_rf, y_train_right45_rf, cv=kf, scoring=scoring, n_jobs=-1)

    print(f"\nResultados da validação cruzada para Random Forest ({n_splits} folds - com SMOTE no Pipeline):")
    for metric_name, scores in cv_results_final_rf_right45.items():
        if metric_name.startswith('test_'):
            print(f"  {metric_name.replace('test_', '').capitalize()} Mean: {scores.mean():.4f} (Std: {scores.std():.4f})")


    f1_scores_right45_rf = cv_results_final_rf_right45['test_f1_sick']
    recall_sick_right45_rf = cv_results_final_rf_right45['test_recall_sick']

    # Fit the pipeline on the entire training data after cross-validation
    pipeline_rf_final_right45.fit(X_train_right45_rf, y_train_right45_rf)

    X_right45_test_local = X_test_right45_rf

    # y_pred_final = pipeline_rf_final_right45.predict(X_right45_test_local)

    # # Avaliar o desempenho
    # print("\n--- AVALIAÇÃO FINAL NO CONJUNTO DE TESTE (20%) ---")
    # print(classification_report(y_test_right45_rf, y_pred_final))
    return f1_scores_right45_rf.mean(), pipeline_rf_final_right45
