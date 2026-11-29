import logging
import os
import joblib
import json
import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, accuracy_score, roc_auc_score, brier_score_loss
from ..config import Config
from ..features.composition_features import CompositionScaler, FEATURE_NAMES

logger = logging.getLogger(__name__)

def _compute_segmented_metrics(y_true: np.ndarray, probs: np.ndarray, meta_slice: list) -> dict:
    segments = {
        'pro': [i for i, m in enumerate(meta_slice) if m.get('dataset') == 'pro'],
        'cm': [i for i, m in enumerate(meta_slice) if m.get('game_mode') == 2],
        'allpick': [i for i, m in enumerate(meta_slice) if m.get('game_mode') == 22],
    }
    out = {}
    for seg_name, idxs in segments.items():
        if len(idxs) < 5:
            continue
        yt = y_true[idxs]
        yp = probs[idxs]
        seg_auc = round(float(roc_auc_score(yt, yp)), 4) if len(np.unique(yt)) > 1 else None
        out[seg_name] = {
            'n': len(idxs),
            'log_loss': round(float(log_loss(yt, yp, labels=[0, 1])), 4),
            'roc_auc': seg_auc,
            'brier_score': round(float(brier_score_loss(yt, yp)), 4),
            'accuracy': round(float(accuracy_score(yt, (yp >= 0.5).astype(int))), 4),
        }
    return out


def train_model(data_dir='data/processed', model_dir='models', reports_dir='reports', eval_patch: int = None, target_patch_weight: float = 1.0):
    # Paths
    x_path = os.path.join(data_dir, 'X.npz')
    y_path = os.path.join(data_dir, 'y.npy')
    meta_path = os.path.join(data_dir, 'meta.joblib')
    comp_path = os.path.join(data_dir, 'composition_delta.npy')

    if not os.path.exists(x_path):
        logger.error(f"Dataset not found at {x_path}. Run build_features first.")
        return

    # Load
    logger.info("Loading dataset...")
    X = sparse.load_npz(x_path)
    y = np.load(y_path)
    meta = joblib.load(meta_path) # list of dicts with start_time
    comp = np.load(comp_path) if os.path.exists(comp_path) else None

    # Check consistency
    if X.shape[0] != len(y) or len(y) != len(meta):
        logger.error("Mismatch in dataset dimensions.")
        return

    # Temporal Split (80/20 global ou congelando últimos 20% de eval_patch)
    n_total = len(y)
    if eval_patch is not None:
        eval_indices = [i for i, m in enumerate(meta) if m.get('patch_id') == eval_patch]
        if len(eval_indices) < 10:
            raise ValueError(f"Poucas partidas para eval_patch={eval_patch} ({len(eval_indices)}).")
        n_eval_train = int(len(eval_indices) * 0.8)
        test_idx = eval_indices[n_eval_train:]
        test_set = set(test_idx)
        train_idx = [i for i in range(n_total) if i not in test_set]
        sample_weight_train = np.array(
            [float(target_patch_weight) if meta[i].get('patch_id') == eval_patch else 1.0 for i in train_idx],
            dtype=np.float32,
        )
    else:
        n_train = int(n_total * 0.8)
        train_idx = list(range(n_train))
        test_idx = list(range(n_train, n_total))
        sample_weight_train = None

    X_train_base = X[train_idx]
    y_train = y[train_idx]
    X_test_base = X[test_idx]
    y_test = y[test_idx]
    meta_test = [meta[i] for i in test_idx]

    logger.info(
        f"Split Temporal (eval_patch={eval_patch}, weight={target_patch_weight}): "
        f"Treino={len(train_idx)}, Teste={len(test_idx)}"
    )

    comp_scaler = None
    if comp is not None:
        logger.info(f"Carregando features de composição: shape={comp.shape}")
        comp_scaler = CompositionScaler()
        comp_train = comp_scaler.fit_transform(comp[train_idx])
        comp_test = comp_scaler.transform(comp[test_idx])

        X_train_full = sparse.hstack([X_train_base, sparse.csr_matrix(comp_train)], format='csr')
        X_test_full = sparse.hstack([X_test_base, sparse.csr_matrix(comp_test)], format='csr')
    else:
        X_train_full = X_train_base
        X_test_full = X_test_base

    # Benchmark: Baseline vs Composição
    logger.info("Executando benchmark comparativo...")
    models_to_test = {
        'lr_c0.1_base': (LogisticRegression(C=0.1, max_iter=1000, solver='lbfgs', random_state=42), X_train_base, X_test_base),
        'lr_c0.1_comp': (LogisticRegression(C=0.1, max_iter=1000, solver='lbfgs', random_state=42), X_train_full, X_test_full),
        'lr_c1.0_base': (LogisticRegression(C=1.0, max_iter=1000, solver='lbfgs', random_state=42), X_train_base, X_test_base),
        'lr_c1.0_comp': (LogisticRegression(C=1.0, max_iter=1000, solver='lbfgs', random_state=42), X_train_full, X_test_full),
    }

    benchmark_results = {}
    for name, (clf, xtr, xte) in models_to_test.items():
        clf.fit(xtr, y_train, sample_weight=sample_weight_train)
        probs_tr = clf.predict_proba(xtr)[:, 1]
        probs_te = clf.predict_proba(xte)[:, 1]

        tr_loss = log_loss(y_train, probs_tr)
        te_loss = log_loss(y_test, probs_te)
        te_auc = roc_auc_score(y_test, probs_te)
        te_brier = brier_score_loss(y_test, probs_te)
        te_acc = accuracy_score(y_test, (probs_te >= 0.5).astype(int))

        benchmark_results[name] = {
            'train_log_loss': round(float(tr_loss), 4),
            'test_log_loss': round(float(te_loss), 4),
            'test_roc_auc': round(float(te_auc), 4),
            'test_brier_score': round(float(te_brier), 4),
            'test_accuracy': round(float(te_acc), 4)
        }
        logger.info(f"{name:15} | LogLoss: {te_loss:.4f} | AUC: {te_auc:.4f} | Brier: {te_brier:.4f} | Acc: {te_acc*100:.2f}%")

    # Escolha do modelo de produção: LR C=0.1 com features de composição
    best_clf, X_tr_prod, X_te_prod = models_to_test['lr_c0.1_comp']
    prod_metrics = benchmark_results['lr_c0.1_comp']
    prod_probs_te = best_clf.predict_proba(X_te_prod)[:, 1]
    segmented_test = _compute_segmented_metrics(y_test, prod_probs_te, meta_test)
    for seg_name, seg_vals in segmented_test.items():
        logger.info(
            f"Teste [{seg_name:8}] (n={seg_vals['n']}) | LogLoss: {seg_vals['log_loss']:.4f} | "
            f"AUC: {seg_vals['roc_auc']} | Brier: {seg_vals['brier_score']:.4f} | Acc: {seg_vals['accuracy']*100:.2f}%"
        )

    # Log dos coeficientes de composição
    if comp is not None:
        comp_coefs = best_clf.coef_[0][-len(FEATURE_NAMES):]
        logger.info("Pesos das Features de Composição no Modelo:")
        for fname, val in zip(FEATURE_NAMES, comp_coefs):
            logger.info(f"  - {fname:<22}: {val:+.4f}")

    # Salvar modelos
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, 'draft_win_lr.joblib')
    joblib.dump(best_clf, model_path)
    logger.info(f"Modelo salvo em {model_path}")

    if comp_scaler is not None:
        scaler_path = os.path.join(model_dir, 'draft_win_scaler.joblib')
        joblib.dump(comp_scaler, scaler_path)
        logger.info(f"Scaler de composição salvo em {scaler_path}")

    # Salvar relatórios
    os.makedirs(reports_dir, exist_ok=True)
    with open(os.path.join(reports_dir, 'tabular_benchmark.json'), 'w') as f:
        json.dump(benchmark_results, f, indent=2)

    metrics = {
        'n_samples': int(n_total),
        'n_train': int(len(train_idx)),
        'n_test': int(len(test_idx)),
        'eval_patch': eval_patch,
        'target_patch_weight': float(target_patch_weight),
        'train_log_loss': prod_metrics['train_log_loss'],
        'test_log_loss': prod_metrics['test_log_loss'],
        'test_roc_auc': prod_metrics['test_roc_auc'],
        'test_brier_score': prod_metrics['test_brier_score'],
        'test_accuracy': prod_metrics['test_accuracy'],
        'segmented_test': segmented_test,
    }
    with open(os.path.join(reports_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Métricas salvas em {os.path.join(reports_dir, 'metrics.json')}")

if __name__ == "__main__":
    import argparse
    from ..logger import setup_logging
    setup_logging()
    parser = argparse.ArgumentParser(description="Treinamento Regressão Logística")
    parser.add_argument("--data-dir", type=str, default="data/processed")
    parser.add_argument("--model-dir", type=str, default="models")
    parser.add_argument("--reports-dir", type=str, default="reports")
    parser.add_argument("--eval-patch", type=int, default=None, help="Congelar últimos 20% deste patch como teste")
    parser.add_argument("--target-patch-weight", type=float, default=1.0, help="Peso amostral no treino para eval_patch")
    args = parser.parse_args()
    train_model(
        data_dir=args.data_dir,
        model_dir=args.model_dir,
        reports_dir=args.reports_dir,
        eval_patch=args.eval_patch,
        target_patch_weight=args.target_patch_weight,
    )

