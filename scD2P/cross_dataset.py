"""Notebook-derived cross-dataset perturbation prediction utilities.

These functions are exposed as reusable Python APIs; dataset-specific execution
cells and hard-coded local file paths are intentionally excluded.
"""

export_dir = 'model_export/cross_dataset'

import numpy as np
import pandas as pd
import os
from scipy.stats import pearsonr
from scipy.spatial.distance import cosine
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from rdkit import Chem
from rdkit.Chem import MACCSkeys, Descriptors
DESC_NAMES = ['MolWt', 'LogP', 'TPSA', 'HBD', 'HBA', 'RotBonds', 'Rings', 'FracCSP3', 'AromRings', 'HeavyAtoms']

def load_maccs_description(path='maccs_keys_description.csv'):
    df = pd.read_csv(path)
    return dict(zip(df.iloc[:, 0].astype(int), df.iloc[:, 1].astype(str)))

def get_drug_features(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fp = MACCSkeys.GenMACCSKeys(mol)
    fp_arr = np.array(fp, dtype=np.float32)[1:]
    desc = np.array([Descriptors.MolWt(mol), Descriptors.MolLogP(mol), Descriptors.TPSA(mol), Descriptors.NumHDonors(mol), Descriptors.NumHAcceptors(mol), Descriptors.NumRotatableBonds(mol), Descriptors.RingCount(mol), Descriptors.FractionCSP3(mol), Descriptors.NumAromaticRings(mol), Descriptors.HeavyAtomCount(mol)], dtype=np.float32)
    return np.concatenate([fp_arr, desc])

def load_drug_features(smiles_path='drug_smiles.csv'):
    df = pd.read_csv(smiles_path)
    rename_dict = {'(+)-JQ1': 'JQ1', 'Navitoclax (ABT-263)': 'Navitoclax'}
    df['drug_name'] = df['drug_name'].replace(rename_dict)
    drug_feat = {}
    for _, row in df.iterrows():
        feat = get_drug_features(row['SMILES'])
        if feat is not None:
            drug_feat[row['drug_name']] = feat
    print(f'  Drug features: {len(drug_feat)} drugs x 176 dims')
    return drug_feat

def kl_divergence(p, q):
    p_soft = np.exp(p - p.max()) / np.exp(p - p.max()).sum()
    q_soft = np.exp(q - q.max()) / np.exp(q - q.max()).sum()
    p_soft = np.clip(p_soft, 1e-10, None)
    q_soft = np.clip(q_soft, 1e-10, None)
    return float(np.sum(p_soft * np.log(p_soft / q_soft)))

def compute_metrics(true, pred, prefix=''):
    r, _ = pearsonr(true, pred)
    r2 = r2_score(true, pred)
    mse = mean_squared_error(true, pred)
    rmse = np.sqrt(mse)
    eucl = np.linalg.norm(true - pred)
    cos_dist = cosine(true, pred)
    cos_sim = 1.0 - cos_dist
    kl = kl_divergence(true, pred)
    p = prefix + '_' if prefix else ''
    return {f'{p}pearson': r, f'{p}r2': r2, f'{p}mse': mse, f'{p}rmse': rmse, f'{p}euclidean': eucl, f'{p}cosine_sim': cos_sim, f'{p}cosine_dist': cos_dist, f'{p}kl_div': kl}

def _deg_regression_metrics(true, pred, prefix):
    true = np.asarray(true, dtype=float).ravel()
    pred = np.asarray(pred, dtype=float).ravel()
    if true.size != pred.size or not (np.isfinite(true).all() and np.isfinite(pred).all()):
        raise ValueError('Invalid expression vectors')
    r = float(pearsonr(true, pred)[0]) if true.size >= 2 and np.ptp(true) > 1e-12 and (np.ptp(pred) > 1e-12) else np.nan
    r2 = float(r2_score(true, pred)) if true.size >= 2 else np.nan
    rmse = float(np.sqrt(mean_squared_error(true, pred)))
    return {f'{prefix}_pearson': r, f'{prefix}_r2': r2, f'{prefix}_rmse': rmse}

def compute_deg_topk_metrics(expr_true, expr_pred, expr_ctrl, genes_shared, top_k=100):
    true, pred, ctrl = (np.asarray(x, dtype=float).ravel() for x in (expr_true, expr_pred, expr_ctrl))
    n = len(genes_shared)
    if n == 0 or any((x.size != n for x in (true, pred, ctrl))):
        raise ValueError('Expression vectors must match shared genes')
    if not all((np.isfinite(x).all() for x in (true, pred, ctrl))):
        raise ValueError('Expression contains NaN/Inf')
    if not isinstance(top_k, (int, np.integer)) or top_k <= 0:
        raise ValueError('top_k must be a positive integer')
    k = min(top_k, n)
    true_delta = true - ctrl
    pred_delta = pred - ctrl
    true_top = np.lexsort((np.arange(n), -np.abs(true_delta)))[:k]
    pred_top = np.lexsort((np.arange(n), -np.abs(pred_delta)))[:k]
    overlap = len(set(true_top) & set(pred_top))
    metrics = {'deg_top100_n': k, 'deg_top100_overlap_count': overlap, 'deg_top100_overlap_rate': overlap / k}
    metrics.update(_deg_regression_metrics(true[true_top], pred[true_top], 'deg100_expr'))
    metrics.update(_deg_regression_metrics(true_delta[true_top], pred_delta[true_top], 'deg100_delta'))
    return (metrics, true_top, pred_top)

def _summarize(df, group_name):
    metric_cols = df.select_dtypes(include=[np.number]).columns
    row = {'group': group_name, 'n_samples': len(df)}
    for c in metric_cols:
        row[f'{c}_mean'] = df[c].mean()
        row[f'{c}_std'] = df[c].std()
    return row

def cross_dataset_prediction(adata_train, model_train, adata_test, model_test, drug_feat_dict, train_name, test_name, alpha=10.0, top_k=100):
    print(f"\n{'=' * 60}")
    print(f'  Cross-dataset: train={train_name} -> test={test_name}')
    print(f"{'=' * 60}")
    out_dir = f'{export_dir}/cross_{train_name}_to_{test_name}'
    os.makedirs(out_dir, exist_ok=True)
    genes_train = list(adata_train.var_names)
    genes_model_train = list(model_train['var_names'])
    genes_test = list(adata_test.var_names)
    genes_shared = sorted(set(genes_train) & set(genes_model_train) & set(genes_test))
    model_gene_index = {gene: i for i, gene in enumerate(genes_model_train)}
    test_gene_index = {gene: i for i, gene in enumerate(genes_test)}
    gene_idx_train = [model_gene_index[g] for g in genes_shared]
    gene_idx_test = [test_gene_index[g] for g in genes_shared]
    print(f'  Shared genes: {len(genes_shared)}')
    if not genes_shared:
        raise ValueError('No shared genes')
    z_b_train = adata_train.obsm['X_zb']
    z_p_train = adata_train.obsm['X_zp']
    obs_train = adata_train.obs.copy()
    lognorm_train = adata_train.layers['lognorm']
    if hasattr(lognorm_train, 'toarray'):
        lognorm_train = lognorm_train.toarray()
    is_ctrl_train = obs_train['is_ctrl'].values
    is_drug_train = ~is_ctrl_train
    cell_lines_train = set(obs_train.loc[is_drug_train, 'cell_line'].unique())
    ctrl_zb_train = {}
    for cl in cell_lines_train:
        mask = is_ctrl_train & (obs_train['cell_line'] == cl).values
        if mask.sum() > 0:
            ctrl_zb_train[cl] = z_b_train[mask].mean(0)
    train_samples = []
    for cl in cell_lines_train:
        if cl not in ctrl_zb_train:
            continue
        cl_mask = is_drug_train & (obs_train['cell_line'] == cl).values
        for d in np.unique(obs_train.loc[cl_mask, 'perturbation'].values):
            if d not in drug_feat_dict:
                continue
            idx = np.where(cl_mask & (obs_train['perturbation'] == d).values)[0]
            if len(idx) < 5:
                continue
            train_samples.append({'cell_line': cl, 'drug': d, 'f_drug': drug_feat_dict[d], 'z_b_ctrl': ctrl_zb_train[cl], 'z_p_true': z_p_train[idx].mean(0)})
    df_train = pd.DataFrame(train_samples)
    if df_train.empty:
        print('  No valid training pairs.')
        return (pd.DataFrame(), pd.DataFrame())
    obs_test = adata_test.obs.copy()
    lognorm_test = adata_test.layers['lognorm']
    if hasattr(lognorm_test, 'toarray'):
        lognorm_test = lognorm_test.toarray()
    is_ctrl_test = obs_test['is_ctrl'].values
    is_drug_test = ~is_ctrl_test
    cell_lines_test = set(obs_test.loc[is_drug_test, 'cell_line'].unique())
    pairs_train = set(zip(df_train['cell_line'], df_train['drug']))
    pairs_test_all = set()
    for cl in cell_lines_test:
        cl_mask = is_drug_test & (obs_test['cell_line'] == cl).values
        for d in np.unique(obs_test.loc[cl_mask, 'perturbation'].values):
            if d in drug_feat_dict:
                pairs_test_all.add((cl, d))
    shared_cls = cell_lines_train & cell_lines_test
    shared_drugs_train = set(df_train['drug'].unique())
    shared_drugs_test = set()
    for cl in cell_lines_test:
        cl_mask = is_drug_test & (obs_test['cell_line'] == cl).values
        shared_drugs_test.update(obs_test.loc[cl_mask, 'perturbation'].unique())
    shared_drugs = shared_drugs_train & shared_drugs_test & set(drug_feat_dict.keys())
    shared_pairs = pairs_train & pairs_test_all
    print(f'  Shared cell_lines: {len(shared_cls)} -> {sorted(shared_cls)}')
    print(f'  Shared drugs: {len(shared_drugs)}')
    print(f'  Shared (cell_line, drug) pairs: {len(shared_pairs)}')
    if not shared_pairs:
        print('  No shared pairs, skipping.')
        return (pd.DataFrame(), pd.DataFrame())
    X_train = np.vstack([np.concatenate([r['f_drug'], r['z_b_ctrl']]) for _, r in df_train.iterrows()])
    Y_train = np.vstack(df_train['z_p_true'].values)
    K_b = z_b_train.shape[1]
    K_p = z_p_train.shape[1]
    reg = Ridge(alpha=alpha).fit(X_train, Y_train)
    print(f'  Trained Ridge: [176 + {K_b}] -> {K_p}, on {len(df_train)} samples')
    nmf_shared = model_train['H_basal'][:, gene_idx_train]
    nmf_pinv = np.linalg.pinv(nmf_shared)
    ctrl_zb_projected = {}
    ctrl_expr_test = {}
    for cl in shared_cls:
        mask = is_ctrl_test & (obs_test['cell_line'] == cl).values
        if mask.sum() > 0:
            ctrl_expr = np.asarray(lognorm_test[mask][:, gene_idx_test].mean(0)).ravel()
            ctrl_expr_test[cl] = ctrl_expr
            z_b_proj = ctrl_expr @ nmf_pinv
            ctrl_zb_projected[cl] = np.clip(z_b_proj, 0, None)
    ridge_coef_shared = model_train['ridge_coef'][gene_idx_train, :]
    ridge_intercept_shared = model_train['ridge_intercept'][gene_idx_train]
    ipca_components_shared = model_train['ipca_components'][:, gene_idx_train]
    ipca_mean_full = np.asarray(model_train['ipca_mean']).ravel()
    if ipca_mean_full.size != model_train['ipca_components'].shape[1]:
        raise ValueError('ipca_mean 与 ipca_components 的基因维度不一致')
    ipca_mean_shared = ipca_mean_full[gene_idx_train]
    results = []
    deg_gene_rows = []
    for cl, d in sorted(shared_pairs):
        if cl not in ctrl_zb_projected:
            continue
        cl_mask = is_drug_test & (obs_test['cell_line'] == cl).values & (obs_test['perturbation'] == d).values
        idx = np.where(cl_mask)[0]
        if len(idx) < 5:
            continue
        expr_true = np.asarray(lognorm_test[idx][:, gene_idx_test].mean(0)).ravel()
        z_b_proj = ctrl_zb_projected[cl]
        f_drug = drug_feat_dict[d]
        x_input = np.concatenate([f_drug, z_b_proj])
        zp_pred = reg.predict(x_input.reshape(1, -1))[0]
        expr_pred = z_b_proj @ ridge_coef_shared.T + ridge_intercept_shared + zp_pred @ ipca_components_shared + ipca_mean_shared
        m = {'cell_line': cl, 'drug': d}
        m.update(compute_metrics(expr_true, expr_pred, prefix='expr'))
        deg_metrics, true_top, pred_top = compute_deg_topk_metrics(expr_true, expr_pred, ctrl_expr_test[cl], genes_shared, top_k=top_k)
        m.update(deg_metrics)
        true_delta = expr_true - ctrl_expr_test[cl]
        pred_delta = expr_pred - ctrl_expr_test[cl]
        for source, top_idx, delta in [('true', true_top, true_delta), ('pred', pred_top, pred_delta)]:
            for rank, gi in enumerate(top_idx, start=1):
                deg_gene_rows.append({'cell_line': cl, 'drug': d, 'source': source, 'rank': rank, 'gene': genes_shared[gi], 'delta': float(delta[gi]), 'abs_delta': float(abs(delta[gi])), 'true_expr': float(expr_true[gi]), 'pred_expr': float(expr_pred[gi]), 'ctrl_expr': float(ctrl_expr_test[cl][gi])})
        results.append(m)
    df_results = pd.DataFrame(results)
    print(f'  Evaluated: {len(df_results)} (cell_line, drug) pairs')
    summary_rows = []
    if not df_results.empty:
        summary_rows.append(_summarize(df_results, 'all'))
        for cl in sorted(df_results['cell_line'].unique()):
            sub = df_results[df_results['cell_line'] == cl]
            summary_rows.append(_summarize(sub, cl))
    df_summary = pd.DataFrame(summary_rows)
    df_results.to_csv(f'{out_dir}/cross_detail.csv', index=False)
    df_summary.to_csv(f'{out_dir}/cross_summary.csv', index=False)
    pd.DataFrame(deg_gene_rows, columns=['cell_line', 'drug', 'source', 'rank', 'gene', 'delta', 'abs_delta', 'true_expr', 'pred_expr', 'ctrl_expr']).to_csv(f'{out_dir}/cross_deg_top100_genes.csv', index=False)
    print(f"\n  {'group':<18s} {'n':>4s} {'r':>7s} {'R2':>7s} {'RMSE':>8s} {'cos':>7s} {'KL':>7s} {'eucl':>8s}")
    for _, row in df_summary.iterrows():
        print(f"  {row['group']:<18s} {row['n_samples']:>4.0f} {row['expr_pearson_mean']:>7.3f} {row['expr_r2_mean']:>7.3f} {row['expr_rmse_mean']:>8.4f} {row['expr_cosine_sim_mean']:>7.3f} {row['expr_kl_div_mean']:>7.4f} {row['expr_euclidean_mean']:>8.3f}")
    if not df_summary.empty:
        print('\n  DEG Top100 (shared genes, absolute change vs control):')
        print(f"  {'group':<18s} {'n':>4s} {'overlap':>8s} {'DEG-r':>8s} {'DEG-R2':>8s} {'DEG-RMSE':>10s} {'delta-r':>8s} {'delta-R2':>9s} {'delta-RMSE':>11s}")
        for _, row in df_summary.iterrows():
            print(f"  {row['group']:<18s} {row['n_samples']:>4.0f} {row['deg_top100_overlap_rate_mean']:>8.3f} {row['deg100_expr_pearson_mean']:>8.3f} {row['deg100_expr_r2_mean']:>8.3f} {row['deg100_expr_rmse_mean']:>10.4f} {row['deg100_delta_pearson_mean']:>8.3f} {row['deg100_delta_r2_mean']:>9.3f} {row['deg100_delta_rmse_mean']:>11.4f}")
    return (df_results, df_summary)
