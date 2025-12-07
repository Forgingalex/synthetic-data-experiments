import json
import matplotlib.pyplot as plt

def main():
    with open('benchmarks/results.json', 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    synthetic = results['synthetic']
    real = results['real']
    
    final_epoch = len(synthetic['perplexity']) - 1
    synthetic_perplexity = synthetic['perplexity'][final_epoch]
    real_perplexity = real['perplexity'][final_epoch]
    
    datasets = ['Synthetic', 'Real']
    perplexities = [synthetic_perplexity, real_perplexity]
    
    plt.figure(figsize=(8, 6))
    plt.bar(datasets, perplexities, color=['#3498db', '#2ecc71'])
    plt.ylabel('Perplexity')
    plt.title('Model Performance: Synthetic vs Real Data')
    plt.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('plots/synthetic_vs_real.png', dpi=150)
    print("Chart saved to plots/synthetic_vs_real.png")

if __name__ == "__main__":
    main()

