"""
Load a real dataset and convert it to the same JSON format as synthetic.json.
Uses a subset of SQuAD (Stanford Question Answering Dataset).
"""

import json
from datasets import load_dataset

def load_squad_subset(num_samples=50):
    """
    Load a subset of SQuAD dataset and convert to QA format.
    
    Args:
        num_samples: Number of QA pairs to extract
    
    Returns:
        List of dictionaries with 'question' and 'answer' keys
    """
    print("Loading SQuAD dataset...")
    # Load SQuAD v2 (includes unanswerable questions, but we'll filter for answerable ones)
    dataset = load_dataset("squad", split="train")
    
    qa_pairs = []
    
    print(f"Extracting {num_samples} QA pairs...")
    for i, example in enumerate(dataset):
        if i >= num_samples:
            break
        
        # SQuAD structure: context, question, answers
        # answers is a dict with 'text' (list) and 'answer_start' (list)
        question = example["question"]
        answers = example["answers"]["text"]
        
        # Use the first answer if available
        if answers and len(answers) > 0:
            answer = answers[0].strip()
            qa_pairs.append({
                "question": question,
                "answer": answer
            })
        
        if (i + 1) % 10 == 0:
            print(f"Processed {i + 1}/{num_samples} examples")
    
    return qa_pairs

def main():
    qa_pairs = load_squad_subset(num_samples=50)
    
    # Save to JSON in the same format as synthetic.json
    output_path = "data/real.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(qa_pairs, f, indent=2, ensure_ascii=False)
    
    print(f"Saved {len(qa_pairs)} QA pairs to {output_path}")

if __name__ == "__main__":
    main()

