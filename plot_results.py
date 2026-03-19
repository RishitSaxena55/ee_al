import pandas as pd
import matplotlib.pyplot as plt

def plot_training_results(csv_path="outputs/training_log.csv"):
    df = pd.read_csv(csv_path)
    
    fig, ax1 = plt.subplots(figsize=(10, 6))

    # Plot Loss
    color = 'tab:red'
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Average Loss', color=color)
    ax1.plot(df['Epoch'], df['Avg_Loss'], color=color, marker='o', label='Training Loss')
    ax1.tick_params(axis='y', labelcolor=color)

    # Plot Active Samples on a secondary Y-axis
    ax2 = ax1.twinx()
    color = 'tab:blue'
    ax2.set_ylabel('Active Samples Left', color=color)
    ax2.plot(df['Epoch'], df['Active_Samples_Left'], color=color, marker='s', label='Active Samples')
    ax2.tick_params(axis='y', labelcolor=color)

    # Highlight the pruning start
    plt.axvline(x=5, color='gray', linestyle='--', alpha=0.5)
    plt.text(5.2, df['Active_Samples_Left'].max()*0.8, 'Pruning Starts', rotation=0, color='gray')

    plt.title('EEPrune: Convergence vs. Computational Efficiency')
    fig.tight_layout()
    plt.savefig('outputs/pruning_curve.png')
    print("Graph saved as 'outputs/pruning_curve.png'")

if __name__ == "__main__":
    plot_training_results()