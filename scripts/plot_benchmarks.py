import pandas as pd
import matplotlib.pyplot as plt
import os
def main():
    path = os.path.join("phase_5_benchmark_reporting","newssumm_baselines_scores.csv")
    if not os.path.exists(path):
        return
    df = pd.read_csv(path)
    os.makedirs("docs/plots", exist_ok=True)
    ci_path = os.path.join("phase_5_benchmark_reporting","newssumm_baselines_scores_with_ci.csv")
    df_ci = None
    if os.path.exists(ci_path):
        df_ci = pd.read_csv(ci_path)
    for metric in ["ROUGE1","ROUGE2","ROUGEL","BERTScore"]:
        plt.figure(figsize=(10,5))
        d = df.sort_values(metric, ascending=False)
        if df_ci is not None:
            dd = df_ci.set_index("model_name").loc[d["model_name"]]
            yerr = (dd[f"{metric}_CI_HIGH"] - dd[f"{metric}_CI_LOW"]) / 2.0
            plt.bar(d["model_name"], d[metric], yerr=yerr, capsize=4)
        else:
            d.plot(x="model_name", y=metric, kind="bar", legend=False)
        plt.tight_layout()
        plt.savefig(os.path.join("docs/plots", f"bench_{metric.lower()}.png"))
    df.to_csv(os.path.join("results","benchmarks_table.csv"), index=False)
if __name__ == "__main__":
    main()
