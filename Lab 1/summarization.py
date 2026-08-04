import os
import random
import pandas as pd
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import evaluate

def load_model(model_name: str = "facebook/bart-large-cnn"):
    """
    Loads the pretrained summarization model and tokenizer.
    Automatically detects if GPU (CUDA) is available for faster inference.
    """
    print(f"Loading pretrained model and tokenizer for '{model_name}'...")
    
    # Select execution device (GPU if available, else CPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
    
    return model, tokenizer, device

def load_data():
    """
    Loads the CNN/DailyMail dataset from Hugging Face, shuffles it with a seed,
    and returns a selection of 20 random validation samples.
    """
    print("Loading CNN/DailyMail validation dataset from Hugging Face...")
    
    # Load validation split directly from Hugging Face datasets
    dataset = load_dataset(
        "abisee/cnn_dailymail",
        "3.0.0",
        split="validation"
    )
    
    # Randomly select 20 documents using seed 42
    print("Selecting 20 random samples using seed 42...")
    samples = dataset.shuffle(seed=42).select(range(20))
    
    return samples

def generate_summary(article: str, model, tokenizer, device):
    """
    Tokenizes the article, truncates to the model's supported maximum input length,
    generates an abstractive summary using beam search, and decodes the result.
    """
    # Tokenize input text and truncate to maximum length of 1024 tokens
    inputs = tokenizer(
        article,
        max_length=1024,
        truncation=True,
        return_tensors="pt"
    ).to(device)
    
    # Generate summary with beam search and defined generation constraints
    summary_ids = model.generate(
        inputs["input_ids"],
        num_beams=4,
        max_length=128,
        min_length=30,
        early_stopping=True
    )
    
    # Decode token IDs back to a text summary, removing special tokens
    summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    return summary

def evaluate_model(predictions: list, references: list):
    """
    Computes average ROUGE-1, ROUGE-2, and ROUGE-L scores
    across all predicted summaries compared to references.
    """
    print("Evaluating performance using the ROUGE metric...")
    
    # Load ROUGE metric from evaluate library
    rouge = evaluate.load("rouge")
    
    # Compute ROUGE scores
    results = rouge.compute(predictions=predictions, references=references)
    
    # Extract ROUGE-1, ROUGE-2, and ROUGE-L
    rouge_scores = {
        "ROUGE-1": results["rouge1"],
        "ROUGE-2": results["rouge2"],
        "ROUGE-L": results["rougeL"]
    }
    
    return rouge_scores

def save_results(summaries_df: pd.DataFrame, metrics_dict: dict):
    """
    Saves generated summaries and evaluation scores to CSV files.
    """
    summaries_file = "summaries.csv"
    rouge_file = "rouge_scores.csv"
    
    print(f"Saving generated summaries to '{summaries_file}'...")
    summaries_df.to_csv(summaries_file, index=False)
    
    print(f"Saving evaluation metrics to '{rouge_file}'...")
    # Prepare metrics dataframe matching the required output schema
    metrics_df = pd.DataFrame([
        {"Metric": metric, "Score": score}
        for metric, score in metrics_dict.items()
    ])
    metrics_df.to_csv(rouge_file, index=False)

def main():
    # 1. Load data
    samples = load_data()
    
    # 2. Load pretrained model
    model_name = "facebook/bart-large-cnn"
    model, tokenizer, device = load_model(model_name)
    
    # 3. Generate summaries
    print("\nGenerating summaries for 20 documents...")
    generated_summaries = []
    reference_summaries = []
    articles = []
    document_ids = []
    
    for i, sample in enumerate(samples):
        doc_num = i + 1
        article_text = sample["article"]
        ref_summary = sample["highlights"]
        
        # Generate summary
        gen_summary = generate_summary(article_text, model, tokenizer, device)
        
        # Record results
        document_ids.append(f"doc_{doc_num}")
        articles.append(article_text)
        reference_summaries.append(ref_summary)
        generated_summaries.append(gen_summary)
        
        # Print comparison for this document
        print("=" * 80)
        print(f"Document Number: {doc_num}")
        print("=" * 80)
        print("Original Article:")
        print(article_text)
        print("-" * 80)
        print("Reference Summary:")
        print(ref_summary)
        print("-" * 80)
        print("Generated Summary:")
        print(gen_summary)
        print("=" * 80 + "\n")
        
    # 4. Evaluate performance
    rouge_scores = evaluate_model(generated_summaries, reference_summaries)
    
    # Display ROUGE scores in specified format
    print("\nAverage ROUGE Scores")
    print(f"ROUGE-1 : {rouge_scores['ROUGE-1']:.3f}")
    print(f"ROUGE-2 : {rouge_scores['ROUGE-2']:.3f}")
    print(f"ROUGE-L : {rouge_scores['ROUGE-L']:.3f}\n")
    
    # 5. Save outputs to CSV files
    summaries_df = pd.DataFrame({
        "Document_ID": document_ids,
        "Original_Article": articles,
        "Reference_Summary": reference_summaries,
        "Generated_Summary": generated_summaries
    })
    
    save_results(summaries_df, rouge_scores)
    print("Process completed successfully!")

if __name__ == "__main__":
    main()
