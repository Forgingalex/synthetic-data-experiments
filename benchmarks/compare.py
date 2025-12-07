import json

def main():
    with open('benchmarks/results.json', 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    synthetic = results['synthetic']
    real = results['real']
    
    print("\nComparison: Synthetic vs Real Data")
    print("=" * 60)
    print(f"{'Metric':<20} {'Synthetic':<20} {'Real':<20}")
    print("-" * 60)
    
    final_epoch = len(synthetic['val_loss']) - 1
    
    print(f"{'Final Val Loss':<20} {synthetic['val_loss'][final_epoch]:<20.4f} {real['val_loss'][final_epoch]:<20.4f}")
    print(f"{'Final Perplexity':<20} {synthetic['perplexity'][final_epoch]:<20.4f} {real['perplexity'][final_epoch]:<20.4f}")
    print(f"{'Avg Val Loss':<20} {sum(synthetic['val_loss'])/len(synthetic['val_loss']):<20.4f} {sum(real['val_loss'])/len(real['val_loss']):<20.4f}")
    print(f"{'Avg Perplexity':<20} {sum(synthetic['perplexity'])/len(synthetic['perplexity']):<20.4f} {sum(real['perplexity'])/len(real['perplexity']):<20.4f}")
    print("=" * 60)

if __name__ == "__main__":
    main()

