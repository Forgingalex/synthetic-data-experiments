"""
Generate synthetic QA pairs using a small language model from HuggingFace.
"""

import json
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch

def generate_qa_pairs(model, tokenizer, num_pairs=50):
    """
    Generate QA pairs using consistent prompts.
    
    Args:
        model: The language model
        tokenizer: The tokenizer
        num_pairs: Number of QA pairs to generate
    
    Returns:
        List of dictionaries with 'question' and 'answer' keys
    """
    qa_pairs = []
    
    # Simple, consistent prompt template
    prompt_template = "Question: {question}\nAnswer:"
    
    # Simple questions to use as seeds
    seed_questions = [
        "What is the capital of France?",
        "How does photosynthesis work?",
        "What is the speed of light?",
        "Who wrote Romeo and Juliet?",
        "What is the largest planet in our solar system?",
        "How do computers work?",
        "What is gravity?",
        "What is the chemical formula for water?",
        "Who invented the telephone?",
        "What is the smallest unit of matter?",
    ]
    
    model.eval()
    
    for i in range(num_pairs):
        # Cycle through seed questions
        seed_q = seed_questions[i % len(seed_questions)]
        prompt = prompt_template.format(question=seed_q)
        
        # Tokenize input
        inputs = tokenizer.encode(prompt, return_tensors="pt")
        
        # Generate answer
        with torch.no_grad():
            outputs = model.generate(
                inputs,
                max_length=inputs.shape[1] + 50,
                num_return_sequences=1,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        
        # Decode the generated text
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract answer (everything after "Answer:")
        if "Answer:" in generated_text:
            answer = generated_text.split("Answer:")[-1].strip()
        else:
            answer = generated_text[len(prompt):].strip()
        
        # Clean up answer (remove any trailing question marks or incomplete sentences)
        answer = answer.split("\n")[0].strip()
        
        qa_pairs.append({
            "question": seed_q,
            "answer": answer
        })
        
        if (i + 1) % 10 == 0:
            print(f"Generated {i + 1}/{num_pairs} QA pairs")
    
    return qa_pairs

def main():
    print("Loading model and tokenizer...")
    # Use GPT-2 small model (124M parameters)
    model_name = "gpt2"
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name)
    
    # Set pad token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    print("Generating QA pairs...")
    qa_pairs = generate_qa_pairs(model, tokenizer, num_pairs=50)
    
    # Save to JSON
    output_path = "data/synthetic.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(qa_pairs, f, indent=2, ensure_ascii=False)
    
    print(f"Saved {len(qa_pairs)} QA pairs to {output_path}")

if __name__ == "__main__":
    main()

