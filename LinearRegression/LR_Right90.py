from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, cross_validate, \
    cross_val_score, StratifiedGroupKFold  # Import cross_validate para múltiplas métricas
from sklearn.metrics import make_scorer, accuracy_score, precision_score, recall_score, f1_score, classification_report
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import train_test_split
import optuna
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import Loaded_Data as DL
import FeatureSelection as FS

selected_model_name = 'feature_extractor_ResNet50V2'
print(f"\nUsando dados right90 para validação cruzada e otimização de LR: {selected_model_name}")



n_splits = 10 # Número de folds para a validação cruzada



# Inicializar KFold para controle explícito dos splits
# kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
kf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
groups_train_right90 = DL.groups_train_right90

# Definir as métricas de avaliação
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

print("\nIniciando otimização de hiperparâmetros com Optuna para Regressão Logística (right90)...")

def objective_lr(trial, groups):
    C = trial.suggest_float('C', 1e-4, 1e4, log=True)
    penalty = trial.suggest_categorical('penalty', ['l1', 'l2'])
    solver = trial.suggest_categorical('solver', ['liblinear']) # 'liblinear' supports 'l1' and 'l2'
    X_train_right90_lr = DL.X_train_right90
    X_test_right90_lr = DL.X_test_right90
    y_train_right90_lr = DL.y_train_right90
    y_test_right90_lr = DL.y_test_right90
    # Calculate the minimum number of samples in the cross-validation folds
    #min_samples_in_fold = np.min([len(train_index) for train_index, test_index in kf.split(X_train_right90_lr, y_train_right90_lr)])

    # Suggest pca_n_components with an upper bound based on the minimum number of samples in a fold
    # It should also be less than the number of features
    # max_pca_components = min(min_samples_in_fold, X_train_right90_lr.shape[1]) # Ensure n_components <= n_samples and n_components <= n_features
    #
    # # Ensure the lower bound for pca_n_components is valid (at least 1)
    # pca_n_components = trial.suggest_int('pca_n_components', 1, max_pca_components)


    print(f"Shape das features: {X_train_right90_lr.shape}")
    print(f"Shape dos labels: {y_train_right90_lr.shape}")
    model_lr = LogisticRegression(
        C=C,
        penalty=penalty,
        solver=solver,
        random_state=42
    )



    # Crie o pipeline DENTRO da função objective para cada trial
    smote = SMOTE(random_state=42)
    pipeline_lr_trial = Pipeline([
        ('scaler', StandardScaler()),
        # ('smote', smote),
        # ('pca', PCA(n_components=pca_n_components)),
        ('calibrated_logistic_regression', model_lr)
    ])

    # Use o pipeline para a validação cruzada no Optuna
    # score = cross_val_score(pipeline_lr_trial, X_train_right90_lr, y_train_right90_lr, cv=kf, scoring='f1', n_jobs=-1)
    score = cross_val_score(pipeline_lr_trial, X_train_right90_lr, y_train_right90_lr, groups=groups,cv=kf, scoring='f1', n_jobs=-1)

    return score.mean()

def train():

    X_train_right90_lr = DL.X_train_right90
    X_test_right90_lr = DL.X_test_right90
    y_train_right90_lr = DL.y_train_right90
    y_test_right90_lr = DL.y_test_right90

    print(f"Shape das features: {X_train_right90_lr.shape}")
    print(f"Shape dos labels: {y_train_right90_lr.shape}")
    groups_train_lr = np.array(DL.groups_train_right90)
    # Crie e execute o estudo Optuna
    study_lr_right90 = optuna.create_study(direction='maximize')
    # study_lr_right90.optimize(objective_lr, n_trials=50) # Ajuste o número de trials se necessário
    study_lr_right90.optimize(lambda trial: objective_lr(trial, groups_train_lr), n_trials=50)

    print("\nOtimização Optuna finalizada para Regressão Logística (right90).")
    print(f"Número de trials finalizados: {len(study_lr_right90.trials)}")
    print("Melhor trial:")
    trial_lr_right90 = study_lr_right90.best_trial

    print(f"  Valor (Recall médio): {trial_lr_right90.value:.4f}")
    print("  Parâmetros: ")
    for key, value in trial_lr_right90.params.items():
        print(f"    {key}: {value}")


    print("\nAvaliando modelo Regressão Logística com melhores hiperparâmetros usando validação cruzada (com SMOTE + PCA no Pipeline - right90)...")

    best_params_lr_right90 = study_lr_right90.best_trial.params

    # Inicialize o modelo final com os melhores hiperparâmetros
    final_model_lr_right90 = LogisticRegression(
        C=best_params_lr_right90['C'],
        penalty=best_params_lr_right90['penalty'],
        solver=best_params_lr_right90['solver'],
        random_state=42
    )

    final_calibrated_model_lr_right90 = CalibratedClassifierCV(final_model_lr_right90, method='isotonic', cv=3)

    # Crie o pipeline final com SMOTE, PCA e o modelo LR com os melhores params
    smote_final = SMOTE(random_state=42)
    pipeline_lr_final_right90 = Pipeline([
        ('scaler', StandardScaler()),
        # ('smote', smote_final),
        # ('pca', PCA(n_components=best_params_lr_right90['pca_n_components'])),
        ('logistic_regression', final_calibrated_model_lr_right90)
    ])

    # n_components_right90_lr = best_params_lr_right90['pca_n_components']


    # Realizar a validação cruzada no pipeline final
    # cv_results_final_lr_right90 = cross_validate(pipeline_lr_final_right90, X_train_right90_lr, y_train_right90_lr, cv=kf, scoring=scoring, n_jobs=-1)
    cv_results_final_lr_right90 = cross_validate(pipeline_lr_final_right90, X_train_right90_lr, y_train_right90_lr, groups=groups_train_lr,cv=kf, scoring=scoring, n_jobs=-1)

    print(f"\nResultados da validação cruzada para Regressão Logística ({n_splits} folds - com SMOTE + PCA no Pipeline - right90):")
    for metric_name, scores in cv_results_final_lr_right90.items():
        if metric_name.startswith('test_'):
            print(f"  {metric_name.replace('test_', '').capitalize()} Mean: {scores.mean():.4f} (Std: {scores.std():.4f})")

    f1_scores_right90 = cv_results_final_lr_right90['test_f1_sick']
    recall_sick_right90 = cv_results_final_lr_right90['test_recall_sick']

    # Fit the pipeline on the entire training data after cross-validation
    pipeline_lr_final_right90.fit(X_train_right90_lr, y_train_right90_lr)

    # Make predictions on the test set
    # y_pred_final = pipeline_lr_final_right90.predict(X_test_right90_lr)

    # # Avaliar o desempenho
    # print("\n--- AVALIAÇÃO FINAL NO CONJUNTO DE TESTE (20%) ---")
    # print(classification_report(y_test_right90_lr, y_pred_final))
    return f1_scores_right90.mean(), pipeline_lr_final_right90
