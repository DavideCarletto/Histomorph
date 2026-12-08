import argparse
import yaml
import numpy as np
import pandas as pd
import pingouin as pg
import matplotlib.pyplot as plt
import seaborn as sns
import os

def load_data(yaml_path):
    with open(yaml_path, 'r') as f:
        data = yaml.safe_load(f)
        
    records = []
    for patient in data.get('patients', []):
        pid = patient.get('id')
        gt = patient.get('gt', {})
        pred = patient.get('pred', {})
        
        records.append({
            'patient_id': pid,
            'gt_nodule_1': gt.get('nodule_1'),
            'pred_nodule_1': pred.get('nodule_1'),
            'gt_nodule_2': gt.get('nodule_2'),
            'pred_nodule_2': pred.get('nodule_2'),
            'gt_b2r': gt.get('b2r'),
            'pred_b2r': pred.get('b2r')
        })
    return pd.DataFrame(records)

def evaluate_and_plot(df, metric_name, gt_col, pred_col, output_dir):
    # Drop N/A rows (e.g. missing nodule_2)
    df_clean = df.dropna(subset=[gt_col, pred_col]).copy()
    if len(df_clean) < 3:
        print(f"\nNot enough data for {metric_name} (n={len(df_clean)}). Skip.")
        return

    print(f"\n--- Metric Evaluation: {metric_name} (n={len(df_clean)}) ---")
    
    # 1. Pearson & Spearman
    # With very small / degenerate samples (e.g. a near-perfect fit at n=3),
    # pingouin's internal t-test can blow up and drop the 'p_val' column
    # instead of raising, so fetch it defensively.
    pearson = pg.corr(df_clean[gt_col], df_clean[pred_col], method='pearson')
    spearman = pg.corr(df_clean[gt_col], df_clean[pred_col], method='spearman')
    pearson_p = pearson['p_val'].values[0] if 'p_val' in pearson.columns else float('nan')
    spearman_p = spearman['p_val'].values[0] if 'p_val' in spearman.columns else float('nan')
    print(f"Pearson (Linear):   r={pearson['r'].values[0]:.3f} (p-val: {pearson_p:.3e})")
    print(f"Spearman (Rank):    r={spearman['r'].values[0]:.3f} (p-val: {spearman_p:.3e})")
    
    # 2. Intraclass Correlation Coefficient (ICC) - Accordo assoluto
    df_long = pd.DataFrame({
        'patient': df_clean['patient_id'].tolist() * 2,
        'rater': ['GT'] * len(df_clean) + ['Pred'] * len(df_clean),
        'score': df_clean[gt_col].tolist() + df_clean[pred_col].tolist()
    })
    icc = pg.intraclass_corr(data=df_long, targets='patient', raters='rater', ratings='score')
    
    # Pingouin ICC2 is the two-way absolute-agreement, single-score ICC.
    icc2 = icc[icc['Type'] == 'ICC2']
    if not icc2.empty:
        print(f"ICC (Accordo Assoluto, ICC2): {icc2['ICC'].values[0]:.3f} (95% CI: {icc2['CI95%'].values[0]})")
    
    # 3. Bland-Altman Plot e Scatterplot
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Scatter plot
    sns.scatterplot(data=df_clean, x=gt_col, y=pred_col, ax=axes[0])
    
    # Disegna la bisettrice perfetta y=x
    min_val = min(df_clean[gt_col].min(), df_clean[pred_col].min())
    max_val = max(df_clean[gt_col].max(), df_clean[pred_col].max())
    axes[0].plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.5, label='Perfect Agreement (y=x)')
    axes[0].set_title(f"{metric_name}: GT vs Pred")
    axes[0].set_xlabel("Ground Truth")
    axes[0].set_ylabel("Prediction")
    axes[0].legend()
    
    # Bland-Altman
    pg.plot_blandaltman(df_clean[gt_col], df_clean[pred_col], ax=axes[1])
    axes[1].set_title(f"Bland-Altman Plot: {metric_name}")
    
    plt.tight_layout()
    out_path = os.path.join(output_dir, f"{metric_name}_evaluation.png")
    plt.savefig(out_path)
    plt.close()
    print(f"-> Plots saved to {out_path}")

def main():
    parser = argparse.ArgumentParser(description="Calcolo Metriche Cliniche per Paper (Noduli, B2R)")
    parser.add_argument("--input_yaml", required=True, help="Percorso al file YAML con risultati GT e Pred")
    parser.add_argument("--output_dir", default="evaluation_results", help="Cartella dove salvare i plot")
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    df = load_data(args.input_yaml)
    
    evaluate_and_plot(df, "Nodule_1", 'gt_nodule_1', 'pred_nodule_1', args.output_dir)
    evaluate_and_plot(df, "Nodule_2", 'gt_nodule_2', 'pred_nodule_2', args.output_dir)
    evaluate_and_plot(df, "B2R", 'gt_b2r', 'pred_b2r', args.output_dir)
    
    # Valuta anche il LOG del B2R (essendo un ratio, il log stabilizza la varianza)
    # Evitiamo valori negativi o zeri puri nel log aggiungendo epsilon se necessario
    df['gt_log_b2r'] = np.log(pd.to_numeric(df['gt_b2r'], errors='coerce') + 1e-6)
    df['pred_log_b2r'] = np.log(pd.to_numeric(df['pred_b2r'], errors='coerce') + 1e-6)
    evaluate_and_plot(df, "Log_B2R", 'gt_log_b2r', 'pred_log_b2r', args.output_dir)

if __name__ == "__main__":
    main()
