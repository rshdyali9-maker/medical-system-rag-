import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "evaluation" / "blind_test_results"
OUTPUT_DIR = PROJECT_ROOT / "evaluation" / "visualizations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def plot_comprehensive_dashboard(results_df: pd.DataFrame):
    # إنشاء لوحة 3x3 لـ 9 مقاييس
    fig, axes = plt.subplots(3, 3, figsize=(20, 15))
    fig.suptitle('RAG Comprehensive Metrics Dashboard (Blind Test)', fontsize=22)

    metrics = [
        ('semantic_similarity', 'Semantic Similarity', 'teal'),
        ('rouge1', 'ROUGE-1 Score', 'orchid'),
        ('bleu', 'BLEU Score', 'goldenrod'),
        ('precision', 'Precision@K', 'mediumseagreen'),
        ('recall', 'Recall (Hit Rate)', 'indianred'),
        ('mrr', 'MRR Score', 'royalblue'),
        ('success', 'Success Rate', 'darkcyan'),
        ('time', 'Response Time (s)', 'peru'),
        ('length_ratio', 'Length Ratio', 'slateblue')
    ]

    for i, (col, title, color) in enumerate(metrics):
        ax = axes[i // 3, i % 3]
        if col in results_df.columns:
            if col in ['success', 'recall']:
                sns.barplot(x=results_df.index, y=results_df[col], ax=ax, color=color)
            else:
                sns.histplot(results_df[col], kde=True, ax=ax, color=color)
            ax.set_title(title, fontweight='bold')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(OUTPUT_DIR / "full_metrics_dashboard.png")
    print(f"📊 Dashboard saved to: {OUTPUT_DIR / 'full_metrics_dashboard.png'}")

def generate_visuals():
    files = list(RESULTS_DIR.glob("*.json"))
    if not files: return
    latest_file = max(files, key=lambda x: x.stat().st_mtime)
    with open(latest_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # تحويل الـ Nested JSON (metrics) إلى أعمدة في DataFrame
    flat_results = [ {**r['metrics'], 'id': r['id']} for r in data.get("results", []) ]
    plot_comprehensive_dashboard(pd.DataFrame(flat_results))

if __name__ == "__main__":
    generate_visuals()