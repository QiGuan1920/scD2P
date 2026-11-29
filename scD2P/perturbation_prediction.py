"""Notebook-derived internal leave-one-drug-out perturbation prediction utilities.

These functions are exposed as reusable Python APIs; dataset-specific execution
cells and hard-coded local file paths are intentionally excluded.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from scipy.spatial.distance import cosine
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from rdkit import Chem
from rdkit.Chem import MACCSkeys, Descriptors
DESC_NAMES = ['MolWt', 'LogP', 'TPSA', 'HBD', 'HBA', 'RotBonds', 'Rings', 'FracCSP3', 'AromRings', 'HeavyAtoms']

export_dir = Path('model_export/internal_perturbation')

def load_maccs_description(path='maccs_keys_description.csv'):
    df = pd.read_csv(path)
    return dict(zip(df.iloc[:, 0].astype(int), df.iloc[:, 1].astype(str)))

def get_drug_features(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fp = np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.float32)[1:]
    desc = np.array([Descriptors.MolWt(mol), Descriptors.MolLogP(mol), Descriptors.TPSA(mol), Descriptors.NumHDonors(mol), Descriptors.NumHAcceptors(mol), Descriptors.NumRotatableBonds(mol), Descriptors.RingCount(mol), Descriptors.FractionCSP3(mol), Descriptors.NumAromaticRings(mol), Descriptors.HeavyAtomCount(mol)], dtype=np.float32)
    return np.concatenate([fp, desc])

def load_drug_features(smiles_path='drug_smiles.csv'):
    df = pd.read_csv(smiles_path)
    drug_feat = {}
    for _, row in df.iterrows():
        feat = get_drug_features(row['SMILES'])
        if feat is not None:
            drug_feat[row['drug_name']] = feat
    print(f'  Drug features: {len(drug_feat)} drugs x 176 dims')
    return drug_feat

def kl_divergence(p, q):
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    ps = np.exp(p - np.max(p))
    qs = np.exp(q - np.max(q))
    ps = np.clip(ps / ps.sum(), 1e-10, None)
    qs = np.clip(qs / qs.sum(), 1e-10, None)
    return float(np.sum(ps * np.log(ps / qs)))

def compute_metrics(true, pred, prefix=''):
    true, pred = (np.asarray(true, dtype=float).ravel(), np.asarray(pred, dtype=float).ravel())
    valid = np.isfinite(true) & np.isfinite(pred)
    true, pred = (true[valid], pred[valid])
    r = float(pearsonr(true, pred).statistic) if len(true) >= 2 and np.std(true) > 0 and (np.std(pred) > 0) else np.nan
    r2 = float(r2_score(true, pred)) if len(true) >= 2 else np.nan
    mse = float(mean_squared_error(true, pred)) if len(true) else np.nan
    rmse = float(np.sqrt(mse))
    euclidean = float(np.linalg.norm(true - pred)) if len(true) else np.nan
    cosine_sim = float(1.0 - cosine(true, pred)) if len(true) and np.linalg.norm(true) > 0 and (np.linalg.norm(pred) > 0) else np.nan
    kl = kl_divergence(true, pred) if len(true) else np.nan
    p = prefix + '_' if prefix else ''
    return {f'{p}pearson': r, f'{p}r2': r2, f'{p}mse': mse, f'{p}rmse': rmse, f'{p}euclidean': euclidean, f'{p}cosine_sim': cosine_sim, f'{p}cosine_dist': 1.0 - cosine_sim, f'{p}kl_div': kl}

def compute_de100_metrics(expr_true, expr_pred, expr_ctrl, top_k=100):
    true, pred, ctrl = (np.asarray(x, dtype=float).ravel() for x in (expr_true, expr_pred, expr_ctrl))
    if not len(true) == len(pred) == len(ctrl):
        raise ValueError('expr_true/expr_pred/expr_ctrl 必须是同一基因顺序、相同长度')
    if not isinstance(top_k, (int, np.integer)) or top_k <= 0:
        raise ValueError('top_k 必须为正整数')
    valid = np.flatnonzero(np.isfinite(true) & np.isfinite(pred) & np.isfinite(ctrl))
    k = min(int(top_k), len(valid))
    if not k:
        return (dict(de100_n=0, de100_overlap_count=0, de100_overlap_rate=np.nan, de100_pearson=np.nan, de100_r2=np.nan, de100_rmse=np.nan), np.array([], dtype=int), np.array([], dtype=int))
    diff_true = true[valid] - ctrl[valid]
    diff_pred = pred[valid] - ctrl[valid]
    true_top = valid[np.lexsort((valid, -np.abs(diff_true)))[:k]]
    pred_top = valid[np.lexsort((valid, -np.abs(diff_pred)))[:k]]
    overlap = np.intersect1d(true_top, pred_top)
    values_true, values_pred = (true[true_top], pred[true_top])
    r = float(pearsonr(values_true, values_pred).statistic) if k >= 2 and np.std(values_true) > 0 and (np.std(values_pred) > 0) else np.nan
    r2 = float(r2_score(values_true, values_pred)) if k >= 2 else np.nan
    rmse = float(np.sqrt(mean_squared_error(values_true, values_pred)))
    return ({'de100_n': k, 'de100_overlap_count': len(overlap), 'de100_overlap_rate': float(len(overlap) / k), 'de100_pearson': r, 'de100_r2': r2, 'de100_rmse': rmse}, true_top, pred_top)

def _mean_rows(matrix, row_indices):
    return np.asarray(matrix[row_indices].mean(axis=0)).ravel().astype(np.float64)

def build_samples(adata, drug_feat_dict):
    obs = adata.obs
    z_b = np.asarray(adata.obsm['X_zb'])
    z_p = np.asarray(adata.obsm['X_zp'])
    lognorm = adata.layers['lognorm']
    is_ctrl = obs['is_ctrl'].to_numpy(dtype=bool)
    cell_lines = obs.loc[~is_ctrl, 'cell_line'].unique()
    samples = []
    for cl in cell_lines:
        cl_mask = (obs['cell_line'] == cl).to_numpy()
        ctrl_idx = np.flatnonzero(is_ctrl & cl_mask)
        if len(ctrl_idx) == 0:
            continue
        ctrl_zb = z_b[ctrl_idx].mean(axis=0)
        ctrl_expr = _mean_rows(lognorm, ctrl_idx)
        cl_drug_mask = ~is_ctrl & cl_mask
        for drug in obs.loc[cl_drug_mask, 'perturbation'].unique():
            if drug not in drug_feat_dict:
                continue
            idx = np.flatnonzero(cl_drug_mask & (obs['perturbation'] == drug).to_numpy())
            if len(idx) < 5:
                continue
            samples.append({'cell_line': cl, 'drug': drug, 'f_drug': drug_feat_dict[drug], 'z_b_ctrl': ctrl_zb, 'z_p_true': z_p[idx].mean(axis=0), 'expr_true': _mean_rows(lognorm, idx), 'expr_ctrl': ctrl_expr})
    return pd.DataFrame(samples)

def _get_features(df, scheme):
    f = np.vstack(df['f_drug'].to_numpy())
    if scheme == 'A':
        return f
    if scheme == 'B':
        return np.hstack([f, np.vstack(df['z_b_ctrl'].to_numpy())])
    raise ValueError('scheme 只能是 A 或 B')

def evaluate_split(train_df, test_df, model, alpha, scheme, gene_names):
    reg = Ridge(alpha=alpha).fit(_get_features(train_df, scheme), np.vstack(train_df['z_p_true'].to_numpy()))
    z_pred = reg.predict(_get_features(test_df, scheme))
    ipca_mean = np.asarray(model['ipca_mean'], dtype=np.float64).ravel()
    components = np.asarray(model['ipca_components'])
    ridge_coef = np.asarray(model['ridge_coef'])
    ridge_intercept = np.asarray(model['ridge_intercept']).ravel()
    if not len(ipca_mean) == components.shape[1] == ridge_coef.shape[0] == len(ridge_intercept) == len(gene_names):
        raise ValueError('ipca_mean、components、ridge 参数或 adata.var_names 的基因维度不一致')
    metric_rows, deg_rows = ([], [])
    for i, (_, item) in enumerate(test_df.iterrows()):
        zp_true = np.asarray(item['z_p_true']).ravel()
        zp_pred = z_pred[i]
        basal_pred = item['z_b_ctrl'] @ ridge_coef.T + ridge_intercept
        expr_pred = np.asarray(basal_pred + zp_pred @ components + ipca_mean).ravel()
        expr_true = np.asarray(item['expr_true']).ravel()
        expr_ctrl = np.asarray(item['expr_ctrl']).ravel()
        record = {'cell_line': item['cell_line'], 'drug': item['drug'], 'split': 'LOO', 'scheme': scheme}
        record.update(compute_metrics(zp_true, zp_pred, prefix='zp'))
        record.update(compute_metrics(expr_true, expr_pred, prefix='expr'))
        deg_metrics, true_top, pred_top = compute_de100_metrics(expr_true, expr_pred, expr_ctrl)
        record.update(deg_metrics)
        metric_rows.append(record)
        true_ranks = {int(idx): rank + 1 for rank, idx in enumerate(true_top)}
        pred_ranks = {int(idx): rank + 1 for rank, idx in enumerate(pred_top)}
        for idx in sorted(true_ranks.keys() | pred_ranks.keys()):
            overlap = idx in true_ranks and idx in pred_ranks
            deg_rows.append({'cell_line': item['cell_line'], 'drug': item['drug'], 'split': 'LOO', 'scheme': scheme, 'gene': str(gene_names[idx]), 'true_top100_rank': true_ranks.get(idx, np.nan), 'pred_top100_rank': pred_ranks.get(idx, np.nan), 'in_overlap': overlap, 'true_expression': float(expr_true[idx]), 'pred_expression': float(expr_pred[idx]), 'ctrl_expression': float(expr_ctrl[idx])})
    return (pd.DataFrame(metric_rows), pd.DataFrame(deg_rows))

def _summarize(detail, group_name, scheme):
    if detail.empty:
        return pd.DataFrame()
    summary = {'cell_line': group_name, 'split': 'LOO', 'scheme': scheme, 'n_samples': len(detail)}
    for col in detail.select_dtypes(include='number').columns:
        summary[f'{col}_mean'] = detail[col].mean()
        summary[f'{col}_std'] = detail[col].std()
    return pd.DataFrame([summary])

def run_loo(df_samples, model, gene_names, scheme, alpha=10.0):
    detail_list, gene_list, summary_list = ([], [], [])
    if scheme == 'A':
        groups = [(cl, df_samples[df_samples['cell_line'] == cl].reset_index(drop=True)) for cl in df_samples['cell_line'].unique()]
    elif scheme == 'B':
        groups = [('pooled', df_samples.reset_index(drop=True))]
    else:
        raise ValueError('scheme 只能是 A 或 B')
    for group_name, group_df in groups:
        if group_df.empty:
            continue
        group_detail_list = []
        for drug in group_df['drug'].unique():
            test_df = group_df[group_df['drug'] == drug]
            train_df = group_df[group_df['drug'] != drug]
            if len(train_df) < (1 if scheme == 'A' else 2):
                continue
            detail, gene_detail = evaluate_split(train_df, test_df, model, alpha, scheme, gene_names)
            detail_list.append(detail)
            group_detail_list.append(detail)
            gene_list.append(gene_detail)
        if group_detail_list:
            summary_list.append(_summarize(pd.concat(group_detail_list, ignore_index=True), group_name, scheme))
    details = pd.concat(detail_list, ignore_index=True) if detail_list else pd.DataFrame()
    genes = pd.concat(gene_list, ignore_index=True) if gene_list else pd.DataFrame()
    summaries = pd.concat(summary_list, ignore_index=True) if summary_list else pd.DataFrame()
    return (details, summaries, genes)

def feature_attribution(df_samples, maccs_desc, out_dir, n_pert, alpha=10.0):
    all_attr = []
    for cl in df_samples['cell_line'].unique():
        cl_data = df_samples[df_samples['cell_line'] == cl]
        if len(cl_data) < 10:
            continue
        F = np.vstack(cl_data['f_drug'].to_numpy())
        Y = np.vstack(cl_data['z_p_true'].to_numpy())
        W = Ridge(alpha=alpha).fit(F, Y).coef_
        for k in range(min(n_pert, W.shape[0])):
            for j in np.argsort(np.abs(W[k, :166]))[::-1][:5]:
                all_attr.append({'cell_line': cl, 'program': f'pert_{k}', 'feature_type': 'MACCS', 'feature_id': int(j + 1), 'feature_desc': maccs_desc.get(int(j + 1), ''), 'coef': float(W[k, j]), 'abs_coef': float(abs(W[k, j]))})
            for j in np.argsort(np.abs(W[k, 166:]))[::-1][:3]:
                j = int(j)
                all_attr.append({'cell_line': cl, 'program': f'pert_{k}', 'feature_type': 'descriptor', 'feature_id': j, 'feature_desc': DESC_NAMES[j], 'coef': float(W[k, j + 166]), 'abs_coef': float(abs(W[k, j + 166]))})
    attr = pd.DataFrame(all_attr, columns=['cell_line', 'program', 'feature_type', 'feature_id', 'feature_desc', 'coef', 'abs_coef'])
    attr.to_csv(out_dir / 'pertpred_attribution.csv', index=False)
    return attr

def _print_summary(detail, title):
    if detail.empty:
        print(f'\n{title}: (no LOO results)')
        return
    cols = ['zp_pearson', 'zp_r2', 'zp_rmse', 'zp_cosine_sim', 'expr_pearson', 'expr_r2', 'expr_rmse', 'de100_overlap_rate', 'de100_pearson', 'de100_r2', 'de100_rmse']
    print(f'\n{title} | split=LOO | n={len(detail)}')
    print(detail[cols].mean().round(4).to_string())

def perturbation_prediction(
    adata,
    model,
    drug_feat_dict,
    prefix,
    maccs_desc_path='maccs_keys_description.csv',
    alpha=10.0,
    scheme='both',
    include_feature_attribution=True,
):
    """Run selected internal LOO scheme(s) and optionally calculate feature attribution.

    Args:
        scheme: ``"A"``, ``"B"``, or ``"both"``.
        include_feature_attribution: Whether to calculate MACCS feature attribution.
    """
    if scheme not in {'A', 'B', 'both'}:
        raise ValueError("scheme must be 'A', 'B', or 'both'")

    out_dir = Path(export_dir) / prefix
    out_dir.mkdir(parents=True, exist_ok=True)
    gene_names = list(adata.var_names)
    df_samples = build_samples(adata, drug_feat_dict)
    if df_samples.empty:
        raise ValueError(
            'No usable cell-line/drug samples. Check control labels, cell counts, and SMILES mappings.'
        )

    n_pert = adata.obsm['X_zp'].shape[1]
    print(
        f"\n{'=' * 64}\n{prefix}: Internal perturbation prediction | LOO only"
        f"\nSamples={len(df_samples)} | cell_lines={df_samples['cell_line'].nunique()}"
        f" | drugs={df_samples['drug'].nunique()} | genes={len(gene_names)}\n{'=' * 64}"
    )

    empty = pd.DataFrame()
    results = {'A': (empty, empty, empty), 'B': (empty, empty, empty)}
    selected_schemes = ('A', 'B') if scheme == 'both' else (scheme,)
    for selected in selected_schemes:
        detail, summary, genes = run_loo(df_samples, model, gene_names, selected, alpha)
        results[selected] = (detail, summary, genes)
        detail.to_csv(out_dir / f'pertpred_{selected}_detail.csv', index=False)
        summary.to_csv(out_dir / f'pertpred_{selected}_summary.csv', index=False)
        genes.to_csv(out_dir / f'pertpred_{selected}_DE100_genes.csv', index=False)
        title = (
            'Scheme A: leave one drug out within each cell line'
            if selected == 'A'
            else 'Scheme B: pooled leave one drug out across cell lines'
        )
        _print_summary(detail, title)
        if selected == 'A' and not summary.empty:
            display_cols = [
                'cell_line', 'n_samples', 'de100_overlap_rate_mean',
                'de100_pearson_mean', 'de100_r2_mean', 'de100_rmse_mean',
            ]
            print('\nScheme A DE100 summary by cell line:')
            print(summary[display_cols].round(4).to_string(index=False))

    a_detail, a_summary, _ = results['A']
    b_detail, b_summary, _ = results['B']
    if scheme == 'both':
        both = pd.concat([a_detail, b_detail], ignore_index=True)
        if not both.empty:
            comparative = both.groupby('scheme', as_index=False).agg(
                n_samples=('drug', 'size'),
                zp_pearson=('zp_pearson', 'mean'),
                expr_pearson=('expr_pearson', 'mean'),
                expr_r2=('expr_r2', 'mean'),
                expr_rmse=('expr_rmse', 'mean'),
                de100_overlap_rate=('de100_overlap_rate', 'mean'),
                de100_pearson=('de100_pearson', 'mean'),
                de100_r2=('de100_r2', 'mean'),
                de100_rmse=('de100_rmse', 'mean'),
            )
            comparative.to_csv(out_dir / 'pertpred_LOO_comparison.csv', index=False)
            print('\nScheme A/B LOO comparison:')
            print(comparative.round(4).to_string(index=False))

    df_attr = pd.DataFrame()
    if include_feature_attribution:
        maccs_desc = load_maccs_description(maccs_desc_path)
        df_attr = feature_attribution(df_samples, maccs_desc, out_dir, n_pert, alpha)

    print(f'\nResults saved to: {out_dir}')
    return (a_detail, a_summary, b_detail, b_summary, df_attr)
