import logging
import os
import shutil
import joblib
import json
import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, accuracy_score, roc_auc_score, brier_score_loss
from ..config import Config
from ..features.composition_features import CompositionScaler, FEATURE_NAMES
from ..features.elo_features import ELO_FEATURE_NAMES
from .stacked_lr import StackedDraftEloModel

logger = logging.getLogger(__name__)

DEFAULT_DATASET_WEIGHTS = {
    'pro': 1.0,
    'community': 0.5,
    'public_cm': 0.0,  # Fase 2: pubs fora do treino (sinal de outra população)
}


def _parse_dataset_weights(spec: str) -> dict:
    if not spec:
        return {}
    weights = {}
    for item in spec.split(','):
        item = item.strip()
        if not item or '=' not in item:
            continue
        key, val = item.split('=', 1)
        weights[key.strip()] = float(val.strip())
    return weights


def _compute_segmented_metrics(y_true: np.ndarray, probs: np.ndarray, meta_slice: list) -> dict:
    segments = {
        'pro': [i for i, m in enumerate(meta_slice) if m.get('dataset') == 'pro'],
        'public_cm': [i for i, m in enumerate(meta_slice) if m.get('dataset') == 'public_cm'],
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


def train_model(
    data_dir='data/processed',
    model_dir='models',
    reports_dir='reports',
    eval_patch: int = None,
    target_patch_weight: float = 1.0,
    eval_pro_ratio: float = None,
    dataset_weights: dict = None,
):
    # Paths
    x_path = os.path.join(data_dir, 'X.npz')
    y_path = os.path.join(data_dir, 'y.npy')
    meta_path = os.path.join(data_dir, 'meta.joblib')
    comp_path = os.path.join(data_dir, 'composition_delta.npy')
    elo_path = os.path.join(data_dir, 'elo_delta.npy')

    if not os.path.exists(x_path):
        logger.error(f"Dataset not found at {x_path}. Run build_features first.")
        return

    if dataset_weights is None:
        dataset_weights = dict(DEFAULT_DATASET_WEIGHTS)

    # Load
    logger.info("Loading dataset...")
    X = sparse.load_npz(x_path)
    y = np.load(y_path)
    meta = joblib.load(meta_path) # list of dicts with start_time
    comp = np.load(comp_path) if os.path.exists(comp_path) else None
    elo = np.load(elo_path) if os.path.exists(elo_path) else None

    # Check consistency
    if X.shape[0] != len(y) or len(y) != len(meta):
        logger.error("Mismatch in dataset dimensions.")
        return

    # Temporal Split (80/20 global ou congelando cauda de eval_patch)
    n_total = len(y)
    if eval_patch is not None:
        eval_indices = [i for i, m in enumerate(meta) if m.get('patch_id') == eval_patch]
        if len(eval_indices) < 10:
            raise ValueError(f"Poucas partidas para eval_patch={eval_patch} ({len(eval_indices)}).")
        if eval_pro_ratio is not None:
            pro_eval_indices = [i for i in eval_indices if meta[i].get('dataset') == 'pro']
            if len(pro_eval_indices) < 5:
                raise ValueError(f"Poucas partidas pro para eval_patch={eval_patch} ({len(pro_eval_indices)}).")
            cutoff_idx = max(1, min(len(pro_eval_indices) - 1, int(len(pro_eval_indices) * (1.0 - eval_pro_ratio))))
            cutoff_time = meta[pro_eval_indices[cutoff_idx]]['start_time']
            test_idx = [i for i in eval_indices if meta[i]['start_time'] >= cutoff_time]
        else:
            n_eval_train = int(len(eval_indices) * 0.8)
            test_idx = eval_indices[n_eval_train:]
        test_set = set(test_idx)
        train_idx = [i for i in range(n_total) if i not in test_set]
    else:
        n_train = int(n_total * 0.8)
        train_idx = list(range(n_train))
        test_idx = list(range(n_train, n_total))

    sample_weight_train = np.array(
        [
            (float(target_patch_weight) if (eval_patch is not None and meta[i].get('patch_id') == eval_patch) else 1.0)
            * float(dataset_weights.get(meta[i].get('dataset'), 1.0))
            for i in train_idx
        ],
        dtype=np.float32,
    )

    X_train_base = X[train_idx]
    y_train = y[train_idx]
    X_test_base = X[test_idx]
    y_test = y[test_idx]
    meta_test = [meta[i] for i in test_idx]

    logger.info(
        f"Split Temporal (eval_patch={eval_patch}, eval_pro_ratio={eval_pro_ratio}, weight={target_patch_weight}, ds_weights={dataset_weights}): "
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

    elo_scaler = None
    if elo is not None:
        logger.info(f"Carregando features de Elo: shape={elo.shape}")
        elo_scaler = CompositionScaler()
        elo_train = elo_scaler.fit_transform(elo[train_idx])
        elo_test = elo_scaler.transform(elo[test_idx])

        X_train_elo = sparse.hstack([X_train_full, sparse.csr_matrix(elo_train)], format='csr')
        X_test_elo = sparse.hstack([X_test_full, sparse.csr_matrix(elo_test)], format='csr')
    else:
        elo_train = None
        elo_test = None
        X_train_elo = X_train_full
        X_test_elo = X_test_full

    # Benchmark: Baseline vs Composição vs Elo
    logger.info("Executando benchmark comparativo...")
    models_to_test = {
        'lr_c0.1_base': (LogisticRegression(C=0.1, max_iter=1000, solver='lbfgs', random_state=42), X_train_base, X_test_base),
        'lr_c0.1_comp': (LogisticRegression(C=0.1, max_iter=1000, solver='lbfgs', random_state=42), X_train_full, X_test_full),
        'lr_c1.0_base': (LogisticRegression(C=1.0, max_iter=1000, solver='lbfgs', random_state=42), X_train_base, X_test_base),
        'lr_c1.0_comp': (LogisticRegression(C=1.0, max_iter=1000, solver='lbfgs', random_state=42), X_train_full, X_test_full),
    }
    if elo is not None:
        models_to_test['lr_c0.1_elo_only'] = (LogisticRegression(C=0.1, max_iter=1000, solver='lbfgs', random_state=42), elo_train, elo_test)
        models_to_test['lr_c0.1_full'] = (LogisticRegression(C=0.1, max_iter=1000, solver='lbfgs', random_state=42), X_train_elo, X_test_elo)
        models_to_test['lr_c1.0_full'] = (LogisticRegression(C=1.0, max_iter=1000, solver='lbfgs', random_state=42), X_train_elo, X_test_elo)
        models_to_test['lr_stacked'] = (StackedDraftEloModel(c_draft=0.01, c_elo=0.05, c_meta=1.0), X_train_elo, X_test_elo)

    benchmark_results = {}
    for name, (clf, xtr, xte) in models_to_test.items():
        if isinstance(clf, StackedDraftEloModel):
            clf.fit(X_train_full, elo_train, y_train, sample_weight=sample_weight_train)
        else:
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
        logger.info(f"{name:17} | LogLoss: {te_loss:.4f} | AUC: {te_auc:.4f} | Brier: {te_brier:.4f} | Acc: {te_acc*100:.2f}%")

    # Escolha do modelo de produção: StackedDraftEloModel se Elo disponível
    prod_key = 'lr_stacked' if elo is not None else 'lr_c0.1_comp'
    best_clf, X_tr_prod, X_te_prod = models_to_test[prod_key]
    prod_metrics = benchmark_results[prod_key]
    prod_probs_te = best_clf.predict_proba(X_te_prod)[:, 1]
    segmented_test = _compute_segmented_metrics(y_test, prod_probs_te, meta_test)
    for seg_name, seg_vals in segmented_test.items():
        logger.info(
            f"Teste [{seg_name:8}] (n={seg_vals['n']}) | LogLoss: {seg_vals['log_loss']:.4f} | "
            f"AUC: {seg_vals['roc_auc']} | Brier: {seg_vals['brier_score']:.4f} | Acc: {seg_vals['accuracy']*100:.2f}%"
        )

    # Log dos coeficientes de composição, Elo e Meta-modelo
    stacked_meta_weights = None
    if isinstance(best_clf, StackedDraftEloModel):
        stacked_meta_weights = best_clf.meta_weights
        logger.info(f"Pesos do Meta-Modelo Stacking: {stacked_meta_weights}")
        if comp is not None:
            comp_coefs = best_clf.draft_model.coef_[0][-len(FEATURE_NAMES):]
            logger.info("Pesos das Features de Composição no Draft Model (C=0.01):")
            for fname, val in zip(FEATURE_NAMES, comp_coefs):
                logger.info(f"  - {fname:<22}: {val:+.4f}")
        elo_coefs = best_clf.elo_model.coef_[0]
        logger.info("Pesos das Features de Elo no Elo Model (C=0.05):")
        for fname, val in zip(ELO_FEATURE_NAMES, elo_coefs):
            logger.info(f"  - {fname:<24}: {val:+.4f}")
    else:
        if comp is not None:
            n_elo_tail = len(ELO_FEATURE_NAMES) if elo is not None else 0
            comp_start = best_clf.coef_[0].shape[0] - len(FEATURE_NAMES) - n_elo_tail
            comp_coefs = best_clf.coef_[0][comp_start:comp_start + len(FEATURE_NAMES)]
            logger.info("Pesos das Features de Composição no Modelo:")
            for fname, val in zip(FEATURE_NAMES, comp_coefs):
                logger.info(f"  - {fname:<22}: {val:+.4f}")
        if elo is not None:
            elo_coefs = best_clf.coef_[0][-len(ELO_FEATURE_NAMES):]
            logger.info("Pesos das Features de Elo no Modelo:")
            for fname, val in zip(ELO_FEATURE_NAMES, elo_coefs):
                logger.info(f"  - {fname:<24}: {val:+.4f}")

    # Salvar modelos
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, 'draft_win_lr.joblib')
    joblib.dump(best_clf, model_path)
    logger.info(f"Modelo salvo em {model_path}")

    if comp_scaler is not None:
        scaler_path = os.path.join(model_dir, 'draft_win_scaler.joblib')
        joblib.dump(comp_scaler, scaler_path)
        logger.info(f"Scaler de composição salvo em {scaler_path}")

    if elo_scaler is not None:
        elo_scaler_path = os.path.join(model_dir, 'draft_win_elo_scaler.joblib')
        joblib.dump(elo_scaler, elo_scaler_path)
        logger.info(f"Scaler de Elo salvo em {elo_scaler_path}")

    src_matchups_path = os.path.join(data_dir, 'matchup_matrix.json')
    if os.path.exists(src_matchups_path):
        dst_matchups_path = os.path.join(model_dir, 'draft_win_matchups.json')
        shutil.copy2(src_matchups_path, dst_matchups_path)
        logger.info(f"Matriz de matchups copiada para {dst_matchups_path}")

    src_elo_path = os.path.join(data_dir, 'elo_state.json')
    if os.path.exists(src_elo_path):
        dst_elo_path = os.path.join(model_dir, 'draft_win_elo.json')
        shutil.copy2(src_elo_path, dst_elo_path)
        logger.info(f"Estado de Elo copiado para {dst_elo_path}")

    # Benchmark Out-of-Time estrito em partidas Pro (ultimos min(500, 20%) jogos Pro)
    pro_oot_benchmark = None
    all_pro_idx = [i for i, m in enumerate(meta) if m.get('dataset') == 'pro']
    if len(all_pro_idx) >= 50:
        n_oot = min(500, max(10, int(len(all_pro_idx) * 0.2)))
        oot_test_idx = all_pro_idx[-n_oot:]
        oot_cutoff_time = meta[oot_test_idx[0]]['start_time']
        oot_train_idx = [i for i in range(n_total) if meta[i]['start_time'] < oot_cutoff_time]
        if len(oot_train_idx) >= 50:
            oot_weights = np.array(
                [float(dataset_weights.get(meta[i].get('dataset'), 1.0)) for i in oot_train_idx],
                dtype=np.float32,
            )
            oot_y_tr = y[oot_train_idx]
            oot_y_te = y[oot_test_idx]

            clf_oot_base = LogisticRegression(C=0.1, max_iter=1000, solver='lbfgs', random_state=42)
            clf_oot_base.fit(X[oot_train_idx], oot_y_tr, sample_weight=oot_weights)
            probs_oot_base = clf_oot_base.predict_proba(X[oot_test_idx])[:, 1]

            pro_oot_benchmark = {
                'n_train': int(len(oot_train_idx)),
                'n_test': int(len(oot_test_idx)),
                'cutoff_time': int(oot_cutoff_time),
                'base': {
                    'log_loss': round(float(log_loss(oot_y_te, probs_oot_base, labels=[0, 1])), 4),
                    'roc_auc': round(float(roc_auc_score(oot_y_te, probs_oot_base)), 4) if len(np.unique(oot_y_te)) > 1 else None,
                    'brier_score': round(float(brier_score_loss(oot_y_te, probs_oot_base)), 4),
                    'accuracy': round(float(accuracy_score(oot_y_te, (probs_oot_base >= 0.5).astype(int))), 4),
                },
            }

            if comp is not None:
                oot_scaler = CompositionScaler()
                oot_comp_tr = oot_scaler.fit_transform(comp[oot_train_idx])
                oot_comp_te = oot_scaler.transform(comp[oot_test_idx])
                X_oot_tr = sparse.hstack([X[oot_train_idx], sparse.csr_matrix(oot_comp_tr)], format='csr')
                X_oot_te = sparse.hstack([X[oot_test_idx], sparse.csr_matrix(oot_comp_te)], format='csr')
                clf_oot_comp = LogisticRegression(C=0.1, max_iter=1000, solver='lbfgs', random_state=42)
                clf_oot_comp.fit(X_oot_tr, oot_y_tr, sample_weight=oot_weights)
                probs_oot_comp = clf_oot_comp.predict_proba(X_oot_te)[:, 1]
                pro_oot_benchmark['comp'] = {
                    'log_loss': round(float(log_loss(oot_y_te, probs_oot_comp, labels=[0, 1])), 4),
                    'roc_auc': round(float(roc_auc_score(oot_y_te, probs_oot_comp)), 4) if len(np.unique(oot_y_te)) > 1 else None,
                    'brier_score': round(float(brier_score_loss(oot_y_te, probs_oot_comp)), 4),
                    'accuracy': round(float(accuracy_score(oot_y_te, (probs_oot_comp >= 0.5).astype(int))), 4),
                }

            if elo is not None:
                oot_elo_scaler = CompositionScaler()
                oot_elo_tr = oot_elo_scaler.fit_transform(elo[oot_train_idx])
                oot_elo_te = oot_elo_scaler.transform(elo[oot_test_idx])

                clf_oot_elo = LogisticRegression(C=0.1, max_iter=1000, solver='lbfgs', random_state=42)
                clf_oot_elo.fit(oot_elo_tr, oot_y_tr, sample_weight=oot_weights)
                probs_oot_elo = clf_oot_elo.predict_proba(oot_elo_te)[:, 1]
                pro_oot_benchmark['elo_only'] = {
                    'log_loss': round(float(log_loss(oot_y_te, probs_oot_elo, labels=[0, 1])), 4),
                    'roc_auc': round(float(roc_auc_score(oot_y_te, probs_oot_elo)), 4) if len(np.unique(oot_y_te)) > 1 else None,
                    'brier_score': round(float(brier_score_loss(oot_y_te, probs_oot_elo)), 4),
                    'accuracy': round(float(accuracy_score(oot_y_te, (probs_oot_elo >= 0.5).astype(int))), 4),
                }

                X_oot_base_for_full = X_oot_tr if comp is not None else X[oot_train_idx]
                X_oot_te_for_full = X_oot_te if comp is not None else X[oot_test_idx]
                X_oot_full_tr = sparse.hstack([X_oot_base_for_full, sparse.csr_matrix(oot_elo_tr)], format='csr')
                X_oot_full_te = sparse.hstack([X_oot_te_for_full, sparse.csr_matrix(oot_elo_te)], format='csr')
                clf_oot_full = LogisticRegression(C=0.1, max_iter=1000, solver='lbfgs', random_state=42)
                clf_oot_full.fit(X_oot_full_tr, oot_y_tr, sample_weight=oot_weights)
                probs_oot_full = clf_oot_full.predict_proba(X_oot_full_te)[:, 1]
                pro_oot_benchmark['full'] = {
                    'log_loss': round(float(log_loss(oot_y_te, probs_oot_full, labels=[0, 1])), 4),
                    'roc_auc': round(float(roc_auc_score(oot_y_te, probs_oot_full)), 4) if len(np.unique(oot_y_te)) > 1 else None,
                    'brier_score': round(float(brier_score_loss(oot_y_te, probs_oot_full)), 4),
                    'accuracy': round(float(accuracy_score(oot_y_te, (probs_oot_full >= 0.5).astype(int))), 4),
                }

                clf_oot_stacked = StackedDraftEloModel(c_draft=0.01, c_elo=0.05, c_meta=1.0)
                clf_oot_stacked.fit(X_oot_base_for_full, oot_elo_tr, oot_y_tr, sample_weight=oot_weights)
                probs_oot_stacked = clf_oot_stacked.predict_proba(X_oot_full_te)[:, 1]
                pro_oot_benchmark['stacked'] = {
                    'log_loss': round(float(log_loss(oot_y_te, probs_oot_stacked, labels=[0, 1])), 4),
                    'roc_auc': round(float(roc_auc_score(oot_y_te, probs_oot_stacked)), 4) if len(np.unique(oot_y_te)) > 1 else None,
                    'brier_score': round(float(brier_score_loss(oot_y_te, probs_oot_stacked)), 4),
                    'accuracy': round(float(accuracy_score(oot_y_te, (probs_oot_stacked >= 0.5).astype(int))), 4),
                    'meta_weights': clf_oot_stacked.meta_weights,
                }

            logger.info(f"Pro OOT Benchmark (n={len(oot_test_idx)}): {pro_oot_benchmark}")

    # Salvar relatórios
    os.makedirs(reports_dir, exist_ok=True)
    with open(os.path.join(reports_dir, 'tabular_benchmark.json'), 'w') as f:
        json.dump(benchmark_results, f, indent=2)

    metrics = {
        'n_samples': int(n_total),
        'n_train': int(len(train_idx)),
        'n_test': int(len(test_idx)),
        'eval_patch': eval_patch,
        'eval_pro_ratio': eval_pro_ratio,
        'target_patch_weight': float(target_patch_weight),
        'dataset_weights': dataset_weights,
        'train_log_loss': prod_metrics['train_log_loss'],
        'test_log_loss': prod_metrics['test_log_loss'],
        'test_roc_auc': prod_metrics['test_roc_auc'],
        'test_brier_score': prod_metrics['test_brier_score'],
        'test_accuracy': prod_metrics['test_accuracy'],
        'segmented_test': segmented_test,
        'stacked_meta_weights': stacked_meta_weights,
        'pro_oot_benchmark': pro_oot_benchmark,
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
    parser.add_argument("--eval-patch", type=int, default=None, help="Congelar cauda deste patch como teste")
    parser.add_argument("--eval-pro-ratio", type=float, default=None, help="Fração final das partidas pro de eval_patch usada como cutoff de teste")
    parser.add_argument("--target-patch-weight", type=float, default=1.0, help="Peso amostral no treino para eval_patch")
    parser.add_argument("--dataset-weights", type=str, default="pro=1.0,community=0.5,public_cm=0.0", help="Pesos por dataset no treino")
    args = parser.parse_args()
    train_model(
        data_dir=args.data_dir,
        model_dir=args.model_dir,
        reports_dir=args.reports_dir,
        eval_patch=args.eval_patch,
        target_patch_weight=args.target_patch_weight,
        eval_pro_ratio=args.eval_pro_ratio,
        dataset_weights=_parse_dataset_weights(args.dataset_weights),
    )

