import pandas as pd
import matplotlib.pyplot as plt

def plot_research_summary(csv_path="outputs/al_performance_curve.csv"):
    df = pd.read_csv(csv_path)
    
    fig, ax1 = plt.subplots(figsize=(12, 7))

    # 1. Plot the AL Accuracy Curve
    color_acc = 'tab:blue'
    ax1.set_xlabel('Active Learning Cycle', fontsize=12)
    ax1.set_ylabel('Validation mIoU', color=color_acc, fontsize=12)
    ax1.plot(df['Cycle'], df['Final_mIoU'], color=color_acc, marker='o', linewidth=3, markersize=10, label='Model Accuracy')
    ax1.tick_params(axis='y', labelcolor=color_acc)
    ax1.grid(True, linestyle='--', alpha=0.6)

    # 2. Plot the Compute Savings (FLOPs)
    ax2 = ax1.twinx()
    color_flops = 'tab:green'
    ax2.set_ylabel('Cumulative GFLOPs Saved (EEPrune)', color=color_flops, fontsize=12)
    # Calculate cumulative savings
    # Use .abs() to flip the negative tracking artifact to positive savings
    cumulative_savings = df['GFLOPs_Saved'].abs().cumsum()
    ax2.bar(df['Cycle'], cumulative_savings, color=color_flops, alpha=0.3, label='Energy Saved')
    ax2.tick_params(axis='y', labelcolor=color_flops)

    # Formatting
    plt.title('Research Results: Data Efficiency (AL) vs. Compute Efficiency (EEPrune)', fontsize=14, pad=20)
    fig.tight_layout()
    
    plt.savefig('outputs/final_research_summary.png', dpi=300)
    print("🚀 Final visualization saved to 'outputs/final_research_summary.png'")

if __name__ == "__main__":
    plot_research_summary()