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
import xgboost as xgb
from sklearn.calibration import CalibratedClassifierCV
import FeatureSelection as FS
import Loaded_Data as DL



n_splits = 10 # Número de folds para a validação cruzada
# Inicializar KFold para controle explícito dos splits
kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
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

def objective_xgb(trial):
    X_train_right90_xgb = DL.X_train_right90
    X_test_right90_xgb = DL.X_test_right90
    y_train_right90_xgb = DL.y_train_right90
    y_test_right90_xgb = DL.y_test_right90

    print(f"Shape das features: {X_train_right90_xgb.shape}")
    print(f"Shape dos labels: {y_train_right90_xgb.shape}")
    n_estimators = trial.suggest_int('n_estimators', 50, 500)
    max_depth = trial.suggest_int('max_depth', 3, 10)
    learning_rate = trial.suggest_float('learning_rate', 0.001, 0.1)
    min_child_weight = trial.suggest_int('min_child_weight', 1, 10)
    subsample = trial.suggest_float('subsample', 0.5, 1.0)
    colsample_bytree = trial.suggest_float('colsample_bytree', 0.5, 1.0)
    gamma = trial.suggest_float('gamma', 0.0, 1.0)
    reg_alpha = trial.suggest_float('reg_alpha', 0.0, 1.0)
    reg_lambda = trial.suggest_float('reg_lambda', 0.0, 1.0)
    scale_pos_weight = trial.suggest_float('scale_pos_weight', 0.0, 1.0)

    min_samples_in_fold = np.min([len(train_index) for train_index, test_index in kf.split(X_train_right90_xgb, y_train_right90_xgb)])
    max_pca_components = min(min_samples_in_fold, X_train_right90_xgb.shape[1])
    pca_n_components = trial.suggest_int('pca_n_components', 1, max_pca_components)


    model_xgb = xgb.XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        min_child_weight=min_child_weight,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        gamma=gamma,
        reg_alpha=reg_alpha,
        reg_lambda=reg_lambda,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        use_label_encoder=False,  # Add this line to avoid the warning
        eval_metric='logloss' # Add this line to suppress the warning and specify metric
    )


    smote = SMOTE(random_state=42)
    pipeline_xgb_trial = Pipeline([
        # ('smote', smote),
        ('pca', PCA(n_components=pca_n_components)),
        ('calibrated_xgboost', model_xgb)
    ])

    score = cross_val_score(pipeline_xgb_trial, X_train_right90_xgb, y_train_right90_xgb, cv=kf, scoring='f1', n_jobs=-1)

    return score.mean()


def train():

    X_train_right90_xgb = DL.X_train_right90
    X_test_right90_xgb = DL.X_test_right90
    y_train_right90_xgb = DL.y_train_right90
    y_test_right90_xgb = DL.y_test_right90

    print(f"Shape das features: {X_train_right90_xgb.shape}")
    print(f"Shape dos labels: {y_train_right90_xgb.shape}")
    print("\nIniciando otimização de hiperparâmetros com Optuna para XGBoost (right90)...")

    study_xgb_right90 = optuna.create_study(direction='maximize')
    study_xgb_right90.optimize(objective_xgb, n_trials=50) # Ajuste o número de trials se necessário

    print("\nOtimização Optuna finalizada para XGBoost (right90).")
    print(f"Número de trials finalizados: {len(study_xgb_right90.trials)}")
    print("Melhor trial:")
    trial_xgb_right90 = study_xgb_right90.best_trial

    print(f"  Valor (Recall médio): {trial_xgb_right90.value:.4f}")
    print("  Parâmetros: ")
    for key, value in trial_xgb_right90.params.items():
        print(f"    {key}: {value}")

    print("\nAvaliando modelo XGBoost com melhores hiperparâmetros usando validação cruzada (com SMOTE + PCA no Pipeline - right90)...")

    best_params_xgb_right90 = study_xgb_right90.best_trial.params

    final_model_xgb_right90 = xgb.XGBClassifier(
        n_estimators=best_params_xgb_right90['n_estimators'],
        max_depth=best_params_xgb_right90['max_depth'],
        learning_rate=best_params_xgb_right90['learning_rate'],
        min_child_weight=best_params_xgb_right90['min_child_weight'],
        subsample=best_params_xgb_right90['subsample'],
        colsample_bytree=best_params_xgb_right90['colsample_bytree'],
        gamma=best_params_xgb_right90['gamma'],
        reg_alpha=best_params_xgb_right90['reg_alpha'],
        reg_lambda=best_params_xgb_right90['reg_lambda'],
        scale_pos_weight=best_params_xgb_right90['scale_pos_weight'],
        random_state=42,
        use_label_encoder=False,  # Add this line to avoid the warning
        eval_metric='logloss' # Add this line to suppress the warning and specify metric
    )
    final_calibrated_model_xgb_right90 = CalibratedClassifierCV(final_model_xgb_right90, method='isotonic', cv=3)

    smote_final = SMOTE(random_state=42)
    pipeline_xgb_final_right90 = Pipeline([
        # ('smote', smote_final),
        ('pca', PCA(n_components=best_params_xgb_right90['pca_n_components'])),
        ('xgboost', final_calibrated_model_xgb_right90)
    ])


    cv_results_final_xgb_right90 = cross_validate(pipeline_xgb_final_right90, X_train_right90_xgb, y_train_right90_xgb, cv=kf, scoring=scoring, n_jobs=-1)

    print(f"\nResultados da validação cruzada para XGBoost ({n_splits} folds - com SMOTE + PCA no Pipeline - right90):")
    for metric_name, scores in cv_results_final_xgb_right90.items():
        if metric_name.startswith('test_'):
            print(f"  {metric_name.replace('test_', '').capitalize()} Mean: {scores.mean():.4f} (Std: {scores.std():.4f})")

    f1_scores_right90_xgb = cv_results_final_xgb_right90['test_f1_sick']
    recall_sick_right90_xgb = cv_results_final_xgb_right90['test_recall_sick']

    pipeline_xgb_final_right90.fit(X_train_right90_xgb, y_train_right90_xgb)
    return f1_scores_right90_xgb.mean(), pipeline_xgb_final_right90

