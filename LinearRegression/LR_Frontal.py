from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, cross_validate, \
    cross_val_score  # Import cross_validate para múltiplas métricas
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
from sklearn.model_selection import StratifiedGroupKFold

import Loaded_Data as DL



selected_model_name = 'feature_extractor_ResNet50V2'
print(f"\nUsando dados frontais para validação cruzada e otimização de LR: {selected_model_name}")


n_splits = 10 # Número de folds para a validação cruzada
groups_train_frontal = np.array(DL.groups_train_frontal)



# Inicializar KFold para controle explícito dos splits
# kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
kf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)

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

print("\nIniciando otimização de hiperparâmetros com Optuna para Regressão Logística (Frontal)...")

def objective_lr(trial, groups):
    C = trial.suggest_float('C', 1e-4, 1e4, log=True)
    penalty = trial.suggest_categorical('penalty', ['l1', 'l2'])
    solver = trial.suggest_categorical('solver', ['liblinear']) # 'liblinear' supports 'l1' and 'l2'
    X_train_frontal_lr = DL.X_train_frontal
    X_test_frontal_lr = DL.X_test_frontal
    y_train_frontal_lr = DL.y_train_frontal
    y_test_frontal_lr = DL.y_test_frontal


    # Calculate the minimum number of samples in the cross-validation folds
    # #min_samples_in_fold = np.min([len(train_index) for train_index, test_index in kf.split(X_train_frontal_lr, y_train_frontal_lr)])

    # Suggest pca_n_components with an upper bound based on the minimum number of samples in a fold
    # It should also be less than the number of features
    # max_pca_components = min(min_samples_in_fold, X_train_frontal_lr.shape[1]) # Ensure n_components <= n_samples and n_components <= n_features
    #
    # # Ensure the lower bound for pca_n_components is valid (at least 1)
    # pca_n_components = trial.suggest_int('pca_n_components', 1, max_pca_components)

    print(f"Shape das features: {X_train_frontal_lr.shape}")
    print(f"Shape dos labels: {y_train_frontal_lr.shape}")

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
        ('logistic_regression', model_lr)
    ])
    print(f"Tipo de groups: {type(groups_train_frontal)}, Shape: {groups_train_frontal.shape}")

    # Use o pipeline para a validação cruzada no Optuna
    # score = cross_val_score(pipeline_lr_trial, X_train_frontal_lr, y_train_frontal_lr, cv=kf, scoring='f1', n_jobs=-1)
    score = cross_val_score(pipeline_lr_trial, X_train_frontal_lr, y_train_frontal_lr, groups=groups, cv=kf, scoring='f1', n_jobs=-1)

    return score.mean()


def train():

    X_train_frontal_lr = DL.X_train_frontal
    X_test_frontal_lr = DL.X_test_frontal
    y_train_frontal_lr = DL.y_train_frontal
    y_test_frontal_lr = DL.y_test_frontal

    print(f"Shape das features: {X_train_frontal_lr.shape}")
    print(f"Shape dos labels: {y_train_frontal_lr.shape}")

    # Crie e execute o estudo Optuna
    groups_train_lr = np.array(DL.groups_train_frontal)
    study_lr_frontal = optuna.create_study(direction='maximize')
    # study_lr_frontal.optimize(objective_lr, n_trials=50) # Ajuste o número de trials se necessário
    study_lr_frontal.optimize(lambda trial: objective_lr(trial, groups_train_lr), n_trials=50)

    print("\nOtimização Optuna finalizada para Regressão Logística (Frontal).")
    print(f"Número de trials finalizados: {len(study_lr_frontal.trials)}")
    print("Melhor trial:")
    trial_lr_frontal = study_lr_frontal.best_trial

    print(f"  Valor (Recall médio): {trial_lr_frontal.value:.4f}")
    print("  Parâmetros: ")
    for key, value in trial_lr_frontal.params.items():
        print(f"    {key}: {value}")


    print("\nAvaliando modelo Regressão Logística com melhores hiperparâmetros usando validação cruzada (com SMOTE + PCA no Pipeline - Frontal)...")

    best_params_lr_frontal = study_lr_frontal.best_trial.params

    # Inicialize o modelo final com os melhores hiperparâmetros
    final_model_lr_frontal = LogisticRegression(
        C=best_params_lr_frontal['C'],
        penalty=best_params_lr_frontal['penalty'],
        solver=best_params_lr_frontal['solver'],
        random_state=42
    )
    final_calibrated_model_lr_frontal = CalibratedClassifierCV(final_model_lr_frontal, method='isotonic', cv=3)

    # Crie o pipeline final com SMOTE, PCA e o modelo LR com os melhores params
    smote_final = SMOTE(random_state=42)
    pipeline_lr_final_frontal = Pipeline([
        ('scaler', StandardScaler()),
        # ('smote', smote_final),
        # ('pca', PCA(n_components=best_params_lr_frontal['pca_n_components'])),
        ('logistic_regression', final_calibrated_model_lr_frontal)
    ])

    # n_components_frontal_lr = best_params_lr_frontal['pca_n_components']


    # Realizar a validação cruzada no pipeline final
    # cv_results_final_lr_frontal = cross_validate(pipeline_lr_final_frontal, X_train_frontal_lr, y_train_frontal_lr, cv=kf, scoring=scoring, n_jobs=-1)
    cv_results_final_lr_frontal = cross_validate(pipeline_lr_final_frontal, X_train_frontal_lr, y_train_frontal_lr,
                                                 groups=groups_train_lr, cv=kf, scoring=scoring, n_jobs=-1)

    print(f"\nResultados da validação cruzada para Regressão Logística ({n_splits} folds - com SMOTE + PCA no Pipeline - Frontal):")
    for metric_name, scores in cv_results_final_lr_frontal.items():
        if metric_name.startswith('test_'):
            print(f"  {metric_name.replace('test_', '').capitalize()} Mean: {scores.mean():.4f} (Std: {scores.std():.4f})")


    f1_scores_frontal = cv_results_final_lr_frontal['test_f1_sick']
    recall_sick_frontal = cv_results_final_lr_frontal['test_recall_sick']

    # Fit the pipeline on the entire training data after cross-validation
    pipeline_lr_final_frontal.fit(X_train_frontal_lr, y_train_frontal_lr)

    # Make predictions on the test set
    # y_pred_final = pipeline_lr_final_frontal.predict(X_test_frontal_lr)

    # # Avaliar o desempenho
    # print("\n--- AVALIAÇÃO FINAL NO CONJUNTO DE TESTE (20%) ---")
    # print(classification_report(y_test_frontal_lr, y_pred_final))
    return f1_scores_frontal.mean(), pipeline_lr_final_frontal
