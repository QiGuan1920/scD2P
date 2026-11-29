"""Notebook-derived external-dataset perturbation prediction utilities.

These functions are exposed as reusable Python APIs; dataset-specific execution
cells and hard-coded local file paths are intentionally excluded.
"""

import os
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from scipy.spatial.distance import cosine
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from rdkit import Chem
from rdkit.Chem import MACCSkeys, Descriptors

def get_drug_features(smiles):
    if not isinstance(smiles, str) or not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fp = np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.float32)[1:]
    desc = np.array([Descriptors.MolWt(mol), Descriptors.MolLogP(mol), Descriptors.TPSA(mol), Descriptors.NumHDonors(mol), Descriptors.NumHAcceptors(mol), Descriptors.NumRotatableBonds(mol), Descriptors.RingCount(mol), Descriptors.FractionCSP3(mol), Descriptors.NumAromaticRings(mol), Descriptors.HeavyAtomCount(mol)], dtype=np.float32)
    return np.concatenate([fp, desc])

def load_drug_features(smiles_path):
    df = pd.read_csv(smiles_path)
    df['drug_name'] = df['drug_name'].replace({'(+)-JQ1': 'JQ1', 'Navitoclax (ABT-263)': 'Navitoclax'})
    drug_feat = {}
    for _, row in df.iterrows():
        feat = get_drug_features(row['SMILES'])
        if feat is not None:
            drug_feat[row['drug_name']] = feat
    print(f'{smiles_path}: {len(drug_feat)} drug features')
    return drug_feat

def mean_expression(X, mask, gene_idx):
    return np.asarray(X[mask][:, gene_idx].mean(axis=0), dtype=float).ravel()

def kl_divergence(p, q):
    p, q = (np.asarray(p, dtype=float), np.asarray(q, dtype=float))
    ps = np.exp(p - p.max())
    ps /= ps.sum()
    qs = np.exp(q - q.max())
    qs /= qs.sum()
    return float(np.sum(ps * np.log(np.clip(ps, 1e-10, None) / np.clip(qs, 1e-10, None))))

def compute_metrics(true, pred, prefix='expr'):
    true = np.asarray(true, dtype=float)
    pred = np.asarray(pred, dtype=float)
    ok = np.isfinite(true) & np.isfinite(pred)
    a, b = (true[ok], pred[ok])
    keys = ['pearson', 'r2', 'mse', 'rmse', 'euclidean', 'cosine_sim', 'kl_div']
    if len(a) < 2:
        return {f'{prefix}_{key}': np.nan for key in keys}
    r = float(pearsonr(a, b)[0]) if np.ptp(a) > 1e-12 and np.ptp(b) > 1e-12 else np.nan
    mse = float(mean_squared_error(a, b))
    cos_sim = float(1 - cosine(a, b)) if np.linalg.norm(a) > 0 and np.linalg.norm(b) > 0 else np.nan
    return {f'{prefix}_pearson': r, f'{prefix}_r2': float(r2_score(a, b)), f'{prefix}_mse': mse, f'{prefix}_rmse': float(np.sqrt(mse)), f'{prefix}_euclidean': float(np.linalg.norm(a - b)), f'{prefix}_cosine_sim': cos_sim, f'{prefix}_kl_div': kl_divergence(a, b)}

def de_regression_metrics(true, pred, prefix):
    true = np.asarray(true, dtype=float)
    pred = np.asarray(pred, dtype=float)
    if true.shape != pred.shape or not (np.isfinite(true).all() and np.isfinite(pred).all()):
        raise ValueError('DEG vectors must have identical finite values')
    r = float(pearsonr(true, pred)[0]) if len(true) >= 2 and np.ptp(true) > 1e-12 and (np.ptp(pred) > 1e-12) else np.nan
    return {f'{prefix}_pearson': r, f'{prefix}_r2': float(r2_score(true, pred)) if len(true) >= 2 else np.nan, f'{prefix}_rmse': float(np.sqrt(mean_squared_error(true, pred))) if len(true) else np.nan}

def compute_de100_metrics(expr_true, expr_pred, expr_ctrl, top_k=100):
    true, pred, ctrl = [np.asarray(x, dtype=float).ravel() for x in (expr_true, expr_pred, expr_ctrl)]
    if not len(true) == len(pred) == len(ctrl) or len(true) == 0:
        raise ValueError('DEG evaluation requires aligned shared genes')
    if not all((np.isfinite(x).all() for x in (true, pred, ctrl))):
        raise ValueError('DEG evaluation contains NaN or Inf')
    if not isinstance(top_k, (int, np.integer)) or top_k <= 0:
        raise ValueError('top_k must be a positive integer')
    k = min(int(top_k), len(true))
    true_delta = true - ctrl
    pred_delta = pred - ctrl
    idx = np.arange(len(true))
    top_true = np.lexsort((idx, -np.abs(true_delta)))[:k]
    top_pred = np.lexsort((idx, -np.abs(pred_delta)))[:k]
    overlap = len(set(top_true) & set(top_pred))
    metrics = {'de100_n': k, 'de100_overlap_count': overlap, 'de100_overlap_rate': overlap / k}
    metrics.update(de_regression_metrics(true[top_true], pred[top_true], 'de100'))
    metrics.update(de_regression_metrics(true_delta[top_true], pred_delta[top_true], 'de100_delta'))
    return (metrics, top_true, top_pred)

def summarize(df, group_name):
    row = {'group': group_name, 'n_samples': len(df)}
    for c in df.select_dtypes(include=[np.number]).columns:
        if c != 'n_cells':
            row[f'{c}_mean'] = df[c].mean()
            row[f'{c}_std'] = df[c].std()
    return row

def print_evaluation_tables(detail, summary):
    if detail.empty:
        print('  [评价] 无满足条件的真实处理组合，无法计算指标。')
        return
    fmt = lambda x: f'{x:.4f}'
    detail_cols = ['cell_line', 'drug', 'n_cells', 'expr_pearson', 'expr_r2', 'expr_rmse', 'de100_overlap_rate', 'de100_pearson', 'de100_r2', 'de100_rmse', 'de100_delta_pearson', 'de100_delta_r2', 'de100_delta_rmse']
    detail_cols = [c for c in detail_cols if c in detail.columns]
    print('\n  [逐药物-细胞系组合的预测指标]')
    print(detail[detail_cols].to_string(index=False, float_format=fmt))
    summary_cols = ['group', 'n_samples', 'expr_pearson_mean', 'expr_pearson_std', 'expr_r2_mean', 'expr_r2_std', 'expr_rmse_mean', 'expr_rmse_std', 'de100_overlap_rate_mean', 'de100_overlap_rate_std', 'de100_pearson_mean', 'de100_r2_mean', 'de100_rmse_mean']
    summary_cols = [c for c in summary_cols if c in summary.columns]
    overall = summary.loc[summary['group'] == 'all', summary_cols]
    print('\n  [当前数据集 × 参考模型的总体汇总：组合等权平均]')
    print(overall.to_string(index=False, float_format=fmt))
    cl_rows = summary.loc[(summary['group'] != 'all') & ~summary['group'].astype(str).str.startswith('drug:'), summary_cols]
    if not cl_rows.empty:
        print('\n  [按细胞系汇总]')
        print(cl_rows.to_string(index=False, float_format=fmt))
    drug_rows = summary.loc[summary['group'].astype(str).str.startswith('drug:'), summary_cols]
    if not drug_rows.empty:
        print('\n  [按药物汇总]')
        print(drug_rows.to_string(index=False, float_format=fmt))

def predict_perturbation_new_dataset(adata_new, model_ref, adata_ref, drug_feat_dict, prefix, pert_col='perturbation', ctrl_label='control', cell_line_col='cell_line', alpha=10.0, top_k=100):
    print(f'\n=== {prefix} ===')
    X_new = adata_new.layers['lognorm'] if 'lognorm' in adata_new.layers else adata_new.X
    obs_new = adata_new.obs.copy()
    is_ctrl_new = (obs_new[pert_col] == ctrl_label).to_numpy()
    is_drug_new = ~is_ctrl_new
    drugs_available = sorted(set(obs_new.loc[is_drug_new, pert_col]) & set(drug_feat_dict))
    genes_shared = sorted(set(adata_new.var_names) & set(adata_ref.var_names))
    if not genes_shared:
        raise ValueError(f'{prefix}: no shared genes')
    idx_new = adata_new.var_names.get_indexer(genes_shared)
    idx_ref = adata_ref.var_names.get_indexer(genes_shared)
    print(f'  shared genes={len(genes_shared)}, available drugs={len(drugs_available)}')
    obs_ref = adata_ref.obs
    z_b_ref = adata_ref.obsm['X_zb']
    z_p_ref = adata_ref.obsm['X_zp']
    is_ctrl_ref = obs_ref['is_ctrl'].to_numpy(dtype=bool)
    cl_ref = obs_ref['cell_line'].to_numpy()
    drug_ref = obs_ref['perturbation'].to_numpy()
    ctrl_zb_ref = {}
    for cl in sorted(set(cl_ref[~is_ctrl_ref])):
        ctrl_mask = is_ctrl_ref & (cl_ref == cl)
        if ctrl_mask.any():
            ctrl_zb_ref[cl] = np.asarray(z_b_ref[ctrl_mask]).mean(axis=0)
    samples = []
    for cl, zb in ctrl_zb_ref.items():
        drug_mask = ~is_ctrl_ref & (cl_ref == cl)
        for d in sorted(set(drug_ref[drug_mask])):
            if d not in drug_feat_dict:
                continue
            idx = np.flatnonzero(drug_mask & (drug_ref == d))
            if len(idx) < 5:
                continue
            samples.append((drug_feat_dict[d], zb, np.asarray(z_p_ref[idx]).mean(axis=0)))
    if not samples:
        raise ValueError(f'{prefix}: no valid reference training profiles')
    X_ref = np.vstack([np.concatenate([f, z]) for f, z, _ in samples])
    Y_ref = np.vstack([p for _, _, p in samples])
    reg = Ridge(alpha=alpha).fit(X_ref, Y_ref)
    nmf_pinv = np.linalg.pinv(model_ref['H_basal'][:, idx_ref])
    if cell_line_col not in obs_new:
        obs_new[cell_line_col] = 'all'
    cl_new = obs_new[cell_line_col].to_numpy()
    drug_new = obs_new[pert_col].to_numpy()
    ctrl_expr_new, ctrl_zb_new = ({}, {})
    for cl in sorted(set(cl_new[is_drug_new])):
        ctrl_mask = is_ctrl_new & (cl_new == cl)
        if not ctrl_mask.any():
            continue
        ctrl_expr = mean_expression(X_new, ctrl_mask, idx_new)
        ctrl_expr_new[cl] = ctrl_expr
        ctrl_zb_new[cl] = np.clip(ctrl_expr @ nmf_pinv, 0, None)
    print(f'  projected cell lines={len(ctrl_zb_new)}, reference profiles={len(samples)}')
    coef = model_ref['ridge_coef'][idx_ref, :]
    intercept = model_ref['ridge_intercept'][idx_ref]
    ipca = model_ref['ipca_components'][:, idx_ref]
    ipca_mean = model_ref['ipca_mean'][idx_ref]
    results, predictions = ([], {})
    for cl, z_b_proj in ctrl_zb_new.items():
        cl_mask = is_drug_new & (cl_new == cl)
        for drug in drugs_available:
            x_input = np.concatenate([drug_feat_dict[drug], z_b_proj])
            z_p_pred = reg.predict(x_input.reshape(1, -1))[0]
            expr_pred = np.asarray(z_b_proj @ coef.T + intercept + z_p_pred @ ipca + ipca_mean).ravel()
            predictions[cl, drug] = {'expr_pred': expr_pred, 'z_p_pred': z_p_pred, 'z_b_proj': z_b_proj, 'deg_rows': []}
            treated_mask = cl_mask & (drug_new == drug)
            n_cells = int(treated_mask.sum())
            if n_cells < 3:
                continue
            expr_true = mean_expression(X_new, treated_mask, idx_new)
            m = {'cell_line': cl, 'drug': drug, 'n_cells': n_cells}
            m.update(compute_metrics(expr_true, expr_pred, prefix='expr'))
            de_metrics, true_top, pred_top = compute_de100_metrics(expr_true, expr_pred, ctrl_expr_new[cl], top_k=top_k)
            m.update(de_metrics)
            true_delta = expr_true - ctrl_expr_new[cl]
            pred_delta = expr_pred - ctrl_expr_new[cl]
            for source, ranks, delta in [('true', true_top, true_delta), ('pred', pred_top, pred_delta)]:
                for rank, gi in enumerate(ranks, 1):
                    predictions[cl, drug]['deg_rows'].append({'cell_line': cl, 'drug': drug, 'source': source, 'rank': rank, 'gene': genes_shared[gi], 'delta': float(delta[gi]), 'abs_delta': float(abs(delta[gi])), 'true_expr': float(expr_true[gi]), 'pred_expr': float(expr_pred[gi]), 'ctrl_expr': float(ctrl_expr_new[cl][gi])})
            results.append(m)
    df_results = pd.DataFrame(results)
    summary_rows = []
    if not df_results.empty:
        summary_rows.append(summarize(df_results, 'all'))
        for cl, sub in df_results.groupby('cell_line'):
            summary_rows.append(summarize(sub, str(cl)))
        for d, sub in df_results.groupby('drug'):
            summary_rows.append(summarize(sub, f'drug:{d}'))
    df_summary = pd.DataFrame(summary_rows)
    print(f'  predicted combinations={len(predictions)}, evaluated={len(df_results)}')
    print_evaluation_tables(df_results, df_summary)
    return (df_results, df_summary, predictions)
