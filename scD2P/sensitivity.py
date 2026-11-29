"""Notebook-derived drug sensitivity classification utilities.

These functions are exposed as reusable Python APIs; dataset-specific execution
cells and hard-coded local file paths are intentionally excluded.
"""

export_dir = 'model_export'

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.preprocessing import MinMaxScaler
import os

def train_and_predict_sensitivity(adata_mix, model_mix, ic50_path, adata_new, drug_names, prefix='cls_ic50_to_new', label_col='sensitivity', cell_line_col='cell_line', ic50_col='IC50', q_low=0.25, q_high=0.75, alpha_cls=1.0, seed=42):
    print(f"\n{'=' * 60}")
    print(f'  {prefix}: IC50-trained classifier → new dataset')
    print(f'  Drugs: {drug_names}')
    print(f"{'=' * 60}")
    out_dir = f'{export_dir}/{prefix}'
    os.makedirs(out_dir, exist_ok=True)
    print(f'\n  --- Part 1: training set (drugs={drug_names}) ---')
    df_ic50 = pd.read_csv(ic50_path).dropna(subset=[ic50_col]).reset_index(drop=True)
    df_ic50_drug = df_ic50[df_ic50['perturbation'].isin(drug_names)].reset_index(drop=True)
    print(f'  IC50 entries for {drug_names}: {len(df_ic50_drug)}')
    obs_mix = adata_mix.obs.copy()
    z_b_mix = adata_mix.obsm['X_zb']
    z_p_mix = adata_mix.obsm['X_zp']
    is_ctrl = obs_mix['is_ctrl'].values
    is_drug = ~is_ctrl
    K_b = z_b_mix.shape[1]
    K_p = z_p_mix.shape[1]
    ctrl_zb = {}
    for cl in obs_mix['cell_line'].unique():
        mask = is_ctrl & (obs_mix['cell_line'] == cl).values
        if mask.sum() > 0:
            ctrl_zb[cl] = z_b_mix[mask].mean(0)
    drug_zp = {}
    for d in drug_names:
        for cl in obs_mix['cell_line'].unique():
            cl_drug_mask = is_drug & (obs_mix['cell_line'] == cl).values & (obs_mix['perturbation'] == d).values
            idx = np.where(cl_drug_mask)[0]
            if len(idx) >= 3:
                drug_zp[cl, d] = z_p_mix[idx].mean(0)
    print(f'  Cell line-drug pairs with z_p: {len(drug_zp)}')
    train_samples = []
    for _, row in df_ic50_drug.iterrows():
        cl, d, ic50 = (row['cell_line'], row['perturbation'], row[ic50_col])
        if (cl, d) not in drug_zp:
            continue
        train_samples.append({'cell_line': cl, 'drug': d, 'ic50': float(ic50), 'z_p': drug_zp[cl, d]})
    df_train = pd.DataFrame(train_samples)
    print(f'  Matched training samples: {len(df_train)}')
    if len(df_train) < 5:
        print('  Too few samples, aborting.')
        return
    ic50_values = df_train['ic50'].values
    q_hi = np.quantile(ic50_values, q_high)
    q_lo = np.quantile(ic50_values, q_low)
    mask_resist = ic50_values <= q_lo
    mask_sens = ic50_values >= q_hi
    mask_keep = mask_sens | mask_resist
    df_train = df_train[mask_keep].reset_index(drop=True)
    y_train = mask_sens[mask_keep].astype(int)
    n_train = len(df_train)
    print(f'  IC50 q_low({q_low})={q_lo:.4f}, q_high({q_high})={q_hi:.4f}')
    print(f'  Kept: {n_train}')
    print(f'  Sensitive={y_train.sum()}, Resistant={n_train - y_train.sum()}')
    if n_train < 4 or y_train.sum() == 0 or y_train.sum() == n_train:
        print('  Insufficient class balance, aborting.')
        return
    X_train = np.vstack(df_train['z_p'].values)
    scaler = MinMaxScaler()
    X_train_s = scaler.fit_transform(X_train)
    clf = LogisticRegression(C=alpha_cls, max_iter=2000, random_state=seed)
    clf.fit(X_train_s, y_train)
    train_auroc = roc_auc_score(y_train, clf.predict_proba(X_train_s)[:, 1])
    print(f'  Training AUROC: {train_auroc:.3f}')
    print(f'\n  --- Part 2: simulated control ---')
    matched_cls = list(set((cl for cl, d in drug_zp.keys())))
    ctrl_mask = is_ctrl & obs_mix['cell_line'].isin(matched_cls).values
    n_ctrl_matched = ctrl_mask.sum()
    print(f'  Control cells from {len(matched_cls)} cell lines: {n_ctrl_matched}')
    if n_ctrl_matched == 0:
        ctrl_mask = is_ctrl
    genes_ref = list(adata_mix.var_names)
    if 'lognorm' in adata_mix.layers:
        expr_mix = adata_mix.layers['lognorm']
    else:
        expr_mix = adata_mix.X
    if hasattr(expr_mix, 'toarray'):
        expr_mix = expr_mix.toarray()
    expr_ctrl_mean = expr_mix[ctrl_mask].mean(0)
    print(f'\n  --- Part 3: project new dataset ---')
    if 'lognorm' in adata_new.layers:
        expr_new = adata_new.layers['lognorm']
    else:
        expr_new = adata_new.X
    if hasattr(expr_new, 'toarray'):
        expr_new = expr_new.toarray()
    genes_new = list(adata_new.var_names)
    genes_shared = sorted(set(genes_new) & set(genes_ref))
    idx_new = [genes_new.index(g) for g in genes_shared]
    idx_ref = [genes_ref.index(g) for g in genes_shared]
    n_shared = len(genes_shared)
    print(f'  Shared genes: {n_shared}')
    expr_shared = expr_new[:, idx_new]
    n_cells = expr_shared.shape[0]
    expr_ctrl_shared = expr_ctrl_mean[idx_ref]
    residual = expr_shared - expr_ctrl_shared[None, :]
    ipca_shared = model_mix['ipca_components'][:, idx_ref]
    ipca_pinv = np.linalg.pinv(ipca_shared)
    z_p_new = residual @ ipca_pinv
    print(f'  Cells: {n_cells}, z_p dim: {K_p}')
    print(f'\n  --- Part 4: predict and evaluate ---')
    X_new = z_p_new
    X_new_s = scaler.transform(X_new)
    y_pred = clf.predict(X_new_s)
    y_prob = clf.predict_proba(X_new_s)[:, 1]
    obs_new = adata_new.obs.copy()
    true_labels = obs_new[label_col].values
    unique_labels = np.unique(true_labels)
    label_map = {}
    for l in unique_labels:
        l_lower = str(l).lower()
        if 'sens' in l_lower or 'resp' in l_lower:
            label_map[l] = 1
        elif 'resist' in l_lower or 'non' in l_lower:
            label_map[l] = 0
    if len(label_map) < len(unique_labels):
        for i, l in enumerate(sorted(unique_labels)):
            if l not in label_map:
                label_map[l] = i
    print(f'  Label mapping: {label_map}')
    y_true = np.array([label_map[l] for l in true_labels])
    metrics = {'accuracy': accuracy_score(y_true, y_pred), 'balanced_accuracy': balanced_accuracy_score(y_true, y_pred), 'f1_macro': f1_score(y_true, y_pred, average='macro'), 'precision_macro': precision_score(y_true, y_pred, average='macro', zero_division=0), 'recall_macro': recall_score(y_true, y_pred, average='macro', zero_division=0), 'auroc': roc_auc_score(y_true, y_prob), 'aupr': average_precision_score(y_true, y_prob)}
    print(f'\n  Cell-level results (n={n_cells}):')
    for k, v in metrics.items():
        print(f'    {k:<22s}: {v:.4f}')
    cm = confusion_matrix(y_true, y_pred)
    print(f'\n  Confusion matrix:')
    print(f"    {'':15s} pred_resist  pred_sens")
    print(f'    true_resist  {cm[0, 0]:>8d}  {cm[0, 1]:>8d}')
    print(f'    true_sens    {cm[1, 0]:>8d}  {cm[1, 1]:>8d}')
    obs_new = obs_new.copy()
    obs_new['y_true'] = y_true
    obs_new['y_prob'] = y_prob
    obs_new['y_pred'] = y_pred
    metrics_sample = {}
    if cell_line_col in obs_new.columns:
        print(f'\n  --- Part 5: aggregate by {cell_line_col} ---')
        df_agg = obs_new.groupby(cell_line_col).agg(y_true_majority=('y_true', lambda x: int(x.mode().iloc[0])), y_prob_mean=('y_prob', 'mean'), n_cells=('y_true', 'count')).reset_index()
        df_agg['y_pred_agg'] = (df_agg['y_prob_mean'] > 0.5).astype(int)
        y_true_agg = df_agg['y_true_majority'].values
        y_prob_agg = df_agg['y_prob_mean'].values
        y_pred_agg = df_agg['y_pred_agg'].values
        if len(np.unique(y_true_agg)) == 2:
            metrics_sample = {'accuracy': accuracy_score(y_true_agg, y_pred_agg), 'balanced_accuracy': balanced_accuracy_score(y_true_agg, y_pred_agg), 'f1_macro': f1_score(y_true_agg, y_pred_agg, average='macro'), 'auroc': roc_auc_score(y_true_agg, y_prob_agg), 'aupr': average_precision_score(y_true_agg, y_prob_agg)}
            print(f'\n  Cell-line-level results (n={len(df_agg)}):')
            for k, v in metrics_sample.items():
                print(f'    {k:<22s}: {v:.4f}')
        df_agg.to_csv(f'{out_dir}/prediction_by_cellline.csv', index=False)
    df_cell = obs_new[[label_col]].copy()
    if cell_line_col in obs_new.columns:
        df_cell[cell_line_col] = obs_new[cell_line_col]
    df_cell['y_true'] = y_true
    df_cell['y_pred'] = y_pred
    df_cell['y_prob'] = y_prob
    df_cell['correct'] = y_true == y_pred
    df_cell.to_csv(f'{out_dir}/prediction_cells.csv', index=False)
    coef = clf.coef_[0]
    feat_names = [f'zp_{k}' for k in range(K_p)]
    df_importance = pd.DataFrame({'feature': feat_names, 'coef': coef, 'abs_coef': np.abs(coef)}).sort_values('abs_coef', ascending=False).reset_index(drop=True)
    df_importance.to_csv(f'{out_dir}/feature_importance.csv', index=False)
    print(f'\n  Top features:')
    for _, row in df_importance.head(10).iterrows():
        print(f"    {row['feature']:<10s} {row['coef']:>+8.4f}")
    return {'metrics_cell': metrics, 'metrics_sample': metrics_sample, 'importance': df_importance, 'clf': clf, 'scaler': scaler, 'z_p_new': z_p_new, 'X_new_s': X_new_s, 'X_train_s': X_train_s, 'y_train': y_train, 'y_true': y_true, 'y_pred': y_pred, 'y_prob': y_prob, 'K_p': K_p, 'df_train': df_train}
