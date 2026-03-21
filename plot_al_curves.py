import pandas as pd
import matplotlib.pyplot as plt
import os

def main():
    csv_path = "outputs/al_performance_curve.csv"
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found.")
        return

    df = pd.read_csv(csv_path)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Data Efficiency (mIoU vs Budget)
    ax1.plot(df['Labeled_Count'], df['Final_mIoU'], marker='o', linestyle='-', color='b', linewidth=2)
    ax1.set_title('Active Learning Data Efficiency', fontsize=14)
    ax1.set_xlabel('Number of Labeled Images', fontsize=12)
    ax1.set_ylabel('Final Exit mIoU', fontsize=12)
    ax1.grid(True, linestyle='--', alpha=0.7)
    
    # Plot 2: Compute Efficiency (GFLOPs Saved vs Budget)
    ax2.plot(df['Labeled_Count'], df['GFLOPs_Saved'].abs(), marker='s', linestyle='-', color='g', linewidth=2)
    ax2.set_title('EEPrune Compute Savings', fontsize=14)
    ax2.set_xlabel('Number of Labeled Images', fontsize=12)
    ax2.set_ylabel('Cumulative GFLOPs Saved', fontsize=12)
    ax2.grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig("outputs/al_curves.png", dpi=300)
    print("📈 Saved learning curves to outputs/al_curves.png")

if __name__ == "__main__":
    main()