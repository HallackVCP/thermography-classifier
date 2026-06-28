import optuna
from imblearn.over_sampling import SMOTE
from sklearn.decomposition import PCA
from sklearn.metrics import make_scorer, accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import cross_val_score, cross_validate, StratifiedKFold, StratifiedGroupKFold
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
import FeatureSelection as FS
import Loaded_Data as DL
from imblearn.pipeline import Pipeline
import numpy as np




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

def objective_svm(trial, groups):
    X_train_right90_svm = DL.X_train_right90
    X_test_right90_svm = DL.X_test_right90
    y_train_right90_svm = DL.y_train_right90
    y_test_right90_svm = DL.y_test_right90
    print(f"Shape das features: {X_train_right90_svm.shape}")
    print(f"Shape dos labels: {y_train_right90_svm.shape}")
    random_state = 42
    # Sugestão de hiperparâmetros para o SVM
    kernel = trial.suggest_categorical('kernel', ['rbf', 'poly', 'linear'])
    C = trial.suggest_float('C', 1e-3, 1e3, log=True)

    svm_params = {'kernel': kernel, 'C': C, 'probability': True, 'random_state': 42}

    # Otimização condicional: sugere parâmetros apenas para o kernel relevante
    if kernel == 'rbf':
        svm_params['gamma'] = trial.suggest_float('gamma', 1e-4, 1e-1, log=True)
    elif kernel == 'poly':
        svm_params['degree'] = trial.suggest_int('degree', 2, 4)
        svm_params['gamma'] = trial.suggest_float('gamma', 1e-4, 1e-1, log=True)
        svm_params['coef0'] = trial.suggest_float('coef0', 0.0, 10.0)


    #min_samples_in_fold = np.min([len(train_index) for train_index, test_index in kf.split(X_train_right90_svm, y_train_right90_svm)])
    # max_pca_components = min(min_samples_in_fold, X_train_right90_svm.shape[1])
    # pca_n_components = trial.suggest_int('pca_n_components', 1, max_pca_components)
    # Montagem do Pipeline
    model_svm = SVC(**svm_params)

    smote = SMOTE(random_state=42)
    pipeline_svm_trial = Pipeline([
        # ('smote', smote),
        ('scaler', StandardScaler()),
        # ('pca', PCA(n_components=pca_n_components)),
        ('calibrated_svm', model_svm)
    ])
    # score = cross_val_score(pipeline_svm_trial, X_train_right90_svm, y_train_right90_svm, cv=kf, scoring='f1', n_jobs=-1)
    score = cross_val_score(pipeline_svm_trial, X_train_right90_svm, y_train_right90_svm, groups=groups,cv=kf, scoring='f1', n_jobs=-1)

    return score.mean()

def train():

    X_train_right90_svm = DL.X_train_right90
    X_test_right90_svm = DL.X_test_right90
    y_train_right90_svm = DL.y_train_right90
    y_test_right90_svm = DL.y_test_right90
    print(f"Shape das features: {X_train_right90_svm.shape}")
    print(f"Shape dos labels: {y_train_right90_svm.shape}")
    print("\nIniciando otimização de hiperparâmetros com Optuna para SVM (right90)...")
    groups_train_svm = DL.groups_train_right90

    study_svm_right90 = optuna.create_study(direction='maximize')
    # study_svm_right90.optimize(objective_svm, n_trials=50) # Ajuste o número de trials se necessário
    study_svm_right90.optimize(lambda trial: objective_svm(trial, groups_train_svm), n_trials=50)

    print("\nOtimização Optuna finalizada para SVM (frontal).")
    print(f"Número de trials finalizados: {len(study_svm_right90.trials)}")
    print("Melhor trial:")
    trial_svm_right90 = study_svm_right90.best_trial

    print(f"  Valor (Recall médio): {trial_svm_right90.value:.4f}")
    print("  Parâmetros: ")
    for key, value in trial_svm_right90.params.items():
        print(f"    {key}: {value}")

    print("\nAvaliando modelo SVM com melhores hiperparâmetros usando validação cruzada (com SMOTE + PCA no Pipeline - frontal)...")

    best_params_svm_right90 = study_svm_right90.best_trial.params

    final_svm_params = {
        'kernel': best_params_svm_right90['kernel'],
        'C': best_params_svm_right90['C'],
        'probability': True,
        'random_state': 42
    }
    if final_svm_params['kernel'] == 'rbf':
        final_svm_params['gamma'] = best_params_svm_right90['gamma']
    elif final_svm_params['kernel'] == 'poly':
        final_svm_params['degree'] = best_params_svm_right90['degree']
        final_svm_params['gamma'] = best_params_svm_right90['gamma']
        final_svm_params['coef0'] = best_params_svm_right90['coef0']

    final_model_svm_right90 = SVC(**final_svm_params)
    final_calibrated_model_svm_right90 = CalibratedClassifierCV(final_model_svm_right90, method='isotonic', cv=3)
    pipeline_svm_final_right90 = Pipeline([
        # ('smote', smote_final),
        ('scaler', StandardScaler()),
        # ('pca', PCA(n_components=best_params_svm_right90['pca_n_components'])),
        ('svm', final_calibrated_model_svm_right90)
    ])
    # cv_results_final_svm_right90 = cross_validate(pipeline_svm_final_right90, X_train_right90_svm, y_train_right90_svm, cv=kf, scoring=scoring, n_jobs=-1)
    cv_results_final_svm_right90 = cross_validate(pipeline_svm_final_right90, X_train_right90_svm, y_train_right90_svm, groups=groups_train_svm,cv=kf, scoring=scoring, n_jobs=-1)
    print(f"\nResultados da validação cruzada para SVM ({n_splits} folds - com SMOTE + PCA no Pipeline - frontal):")
    for metric_name, scores in cv_results_final_svm_right90.items():
        if metric_name.startswith('test_'):
            print(f"  {metric_name.replace('test_', '').capitalize()} Mean: {scores.mean():.4f} (Std: {scores.std():.4f})")
    f1_scores_right90_svm = cv_results_final_svm_right90['test_f1_sick']
    recall_sick_right90_svm = cv_results_final_svm_right90['test_recall_sick']
    pipeline_svm_final_right90.fit(X_train_right90_svm, y_train_right90_svm)
    return f1_scores_right90_svm.mean(), pipeline_svm_final_right90
