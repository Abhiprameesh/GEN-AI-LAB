"""
Multilingual Machine Translation using Hugging Face Transformers
Translates English text into Hindi, French, and German using NLLB-200.
Evaluates results using BLEU and SacreBLEU metrics on the FLORES-200 dataset.
"""

import os
import sys
import random

# Reconfigure console streams to handle UTF-8 printing of Hindi script on Windows
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except AttributeError:
        pass

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import evaluate
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import datasets


def load_model(model_name: str):
    """
    Loads the pretrained translation model and its tokenizer from Hugging Face.
    Sends the model to the GPU (CUDA) if available, otherwise defaults to CPU.
    
    Args:
        model_name (str): The identifier of the Hugging Face model.
        
    Returns:
        tuple: (tokenizer, model, device)
    """
    print(f"[1/6] Loading model and tokenizer for: {model_name}...")
    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    
    # Check if GPU is available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    model = model.to(device)
    
    return tokenizer, model, device


def load_dataset():
    """
    Downloads and loads the FLORES-200 translation dataset from Hugging Face
    separately for English, Hindi, French, and German. Asserts that the datasets
    are parallel (aligned line-by-line).
    
    Returns:
        dict: A dictionary containing lists of parallel sentences for all 4 languages.
    """
    print("[2/6] Loading Flores-200 datasets from Hugging Face...")
    # Use Muennighoff/flores200, which contains the public dev/devtest splits
    # eng_Latn = English, hin_Deva = Hindi, fra_Latn = French, deu_Latn = German
    en_ds = datasets.load_dataset("tomasmajercik/flores-parquet", "eng_Latn", split="validation")
    hi_ds = datasets.load_dataset("tomasmajercik/flores-parquet", "hin_Deva", split="validation")
    fr_ds = datasets.load_dataset("tomasmajercik/flores-parquet", "fra_Latn", split="validation")
    de_ds = datasets.load_dataset("tomasmajercik/flores-parquet", "deu_Latn", split="validation")
    
    num_sentences = len(en_ds)
    print(f"Datasets successfully loaded. Found {num_sentences} parallel sentences.")
    
    # Ensure they are perfectly aligned in size
    assert len(hi_ds) == num_sentences, "Hindi dataset size mismatch!"
    assert len(fr_ds) == num_sentences, "French dataset size mismatch!"
    assert len(de_ds) == num_sentences, "German dataset size mismatch!"
    
    # Extract raw sentences
    dataset_dict = {
        "english": [item["sentence"] for item in en_ds],
        "hindi": [item["sentence"] for item in hi_ds],
        "french": [item["sentence"] for item in fr_ds],
        "german": [item["sentence"] for item in de_ds]
    }
    
    return dataset_dict


def translate_text(text: str, tokenizer, model, src_lang: str, tgt_lang: str, device: str):
    """
    Translates a single piece of text from src_lang to tgt_lang using the model.
    
    Args:
        text (str): Source text to translate.
        tokenizer: Pretrained model tokenizer.
        model: Pretrained translation model.
        src_lang (str): Source language BCP-47 code (e.g. 'eng_Latn').
        tgt_lang (str): Target language BCP-47 code (e.g. 'hin_Deva').
        device (str): Device to run inference on.
        
    Returns:
        str: Generated translation.
    """
    # Configure the tokenizer source language
    tokenizer.src_lang = src_lang
    
    # Tokenize input text and move tensors to device
    inputs = tokenizer(text, return_tensors="pt").to(device)
    
    # Set the target language token ID
    forced_bos_token_id = tokenizer.convert_tokens_to_ids(tgt_lang)
    
    # Generate translation output IDs
    with torch.no_grad():
        translated_tokens = model.generate(
            **inputs,
            forced_bos_token_id=forced_bos_token_id,
            max_length=128
        )
        
    # Decode token IDs back to text
    translation = tokenizer.batch_decode(translated_tokens, skip_special_tokens=True)[0]
    return translation


def translate_dataset(dataset_dict: dict, tokenizer, model, device: str):
    """
    Selects 20 random English sentences and translates them to Hindi, French, and German.
    Displays results for each sentence to console in real-time.
    
    Args:
        dataset_dict (dict): Dictionary of aligned languages.
        tokenizer: Pretrained tokenizer.
        model: Pretrained model.
        device (str): Running device.
        
    Returns:
        list: List of dictionaries containing source, reference, and generated sentences.
    """
    print("[3/6] Starting translation process for 20 randomly selected sentences...")
    
    # Set seed for reproducibility
    random.seed(42)
    num_sentences = len(dataset_dict["english"])
    sampled_indices = random.sample(range(num_sentences), 20)
    
    translations = []
    
    # Translate and print results
    for i, idx in enumerate(sampled_indices):
        english = dataset_dict["english"][idx]
        ref_hindi = dataset_dict["hindi"][idx]
        ref_french = dataset_dict["french"][idx]
        ref_german = dataset_dict["german"][idx]
        
        print(f"\nProcessing Sentence {i+1}/20 (Original Index: {idx})...")
        
        # Translate to target languages using NLLB language codes
        gen_hindi = translate_text(english, tokenizer, model, "eng_Latn", "hin_Deva", device)
        gen_french = translate_text(english, tokenizer, model, "eng_Latn", "fra_Latn", device)
        gen_german = translate_text(english, tokenizer, model, "eng_Latn", "deu_Latn", device)
        
        row = {
            "Sentence_ID": i + 1,
            "English": english,
            "Reference_Hindi": ref_hindi,
            "Generated_Hindi": gen_hindi,
            "Reference_French": ref_french,
            "Generated_French": gen_french,
            "Reference_German": ref_german,
            "Generated_German": gen_german
        }
        
        translations.append(row)
        
        # Print formatted output as requested
        print("-" * 60)
        print(f"Sentence Number: {row['Sentence_ID']}")
        print(f"English Sentence: {row['English']}")
        print(f"Reference Hindi: {row['Reference_Hindi']}")
        print(f"Generated Hindi: {row['Generated_Hindi']}")
        print(f"Reference French: {row['Reference_French']}")
        print(f"Generated French: {row['Generated_French']}")
        print(f"Reference German: {row['Reference_German']}")
        print(f"Generated German: {row['Generated_German']}")
        print("-" * 60)
        
    return translations


def evaluate_translations(translations: list):
    """
    Evaluates translation quality for each target language pair.
    Computes corpus-level BLEU and SacreBLEU scores.
    
    Args:
        translations (list): List of sentence dictionaries.
        
    Returns:
        dict: A dictionary of metric scores mapped by language.
    """
    print("\n[4/6] Evaluating translations with BLEU and SacreBLEU...")
    
    # Load metrics from Hugging Face Evaluate
    bleu_metric = evaluate.load("bleu")
    sacrebleu_metric = evaluate.load("sacrebleu")
    
    languages = {
        "Hindi": ("Reference_Hindi", "Generated_Hindi"),
        "French": ("Reference_French", "Generated_French"),
        "German": ("Reference_German", "Generated_German")
    }
    
    scores = {}
    
    for lang, (ref_col, gen_col) in languages.items():
        predictions = [row[gen_col] for row in translations]
        # References must be a list of lists of strings for the BLEU metrics
        references = [[row[ref_col]] for row in translations]
        
        # 1. Compute BLEU (scale [0, 1] multiplied by 100 for consistency)
        bleu_results = bleu_metric.compute(predictions=predictions, references=references)
        bleu_score = bleu_results["bleu"] * 100 if (bleu_results and "bleu" in bleu_results) else 0.0
        
        # 2. Compute SacreBLEU (returns score in [0, 100])
        sacrebleu_results = sacrebleu_metric.compute(predictions=predictions, references=references)
        sacrebleu_score = sacrebleu_results["score"] if (sacrebleu_results and "score" in sacrebleu_results) else 0.0
        
        scores[lang] = {
            "BLEU": bleu_score,
            "SacreBLEU": sacrebleu_score
        }
        
        # Display results on console
        print(f"English -> {lang}")
        print(f"  BLEU: {bleu_score:.4f}")
        print(f"  SacreBLEU: {sacrebleu_score:.4f}")
        
    return scores


def save_results(translations: list, scores: dict):
    """
    Saves translations and computed scores to CSV files as specified.
    
    Args:
        translations (list): List of translation results.
        scores (dict): Dictionary of evaluation scores.
    """
    print("\n[5/6] Saving results to CSV files...")
    
    # Save translations
    df_trans = pd.DataFrame(translations)
    cols = [
        "Sentence_ID", "English",
        "Reference_Hindi", "Generated_Hindi",
        "Reference_French", "Generated_French",
        "Reference_German", "Generated_German"
    ]
    df_trans = df_trans[cols]
    df_trans.to_csv("translations.csv", index=False, encoding="utf-8-sig")
    print("Saved translations to translations.csv")
    
    # Save evaluation scores
    scores_rows = []
    for lang, metrics in scores.items():
        scores_rows.append({
            "Language": f"English -> {lang}",
            "BLEU": metrics["BLEU"],
            "SacreBLEU": metrics["SacreBLEU"]
        })
    df_scores = pd.DataFrame(scores_rows)
    df_scores.to_csv("evaluation_scores.csv", index=False)
    print("Saved scores to evaluation_scores.csv")


def plot_scores(scores: dict):
    """
    Generates and saves a premium comparison chart comparing BLEU and SacreBLEU
    scores across target languages using Matplotlib.
    
    Args:
        scores (dict): Dictionary of evaluation scores.
    """
    print("\n[6/6] Generating evaluation scores visualization...")
    
    languages = list(scores.keys())
    bleu_scores = [scores[lang]["BLEU"] for lang in languages]
    sacrebleu_scores = [scores[lang]["SacreBLEU"] for lang in languages]
    
    x = np.arange(len(languages))
    width = 0.35
    
    # Use Outfit or Outfit-like clean design
    fig, ax = plt.subplots(figsize=(9, 6.5))
    
    # Custom premium palette
    bleu_color = "#3F51B5"       # Premium Indigo
    sacre_color = "#009688"      # Premium Teal
    
    rects1 = ax.bar(x - width/2, bleu_scores, width, label='BLEU (0-100)', color=bleu_color, edgecolor='none', alpha=0.9)
    rects2 = ax.bar(x + width/2, sacrebleu_scores, width, label='SacreBLEU (0-100)', color=sacre_color, edgecolor='none', alpha=0.9)
    
    # Customize labels and fonts
    ax.set_ylabel('Score (Percentage)', fontsize=12, fontweight='bold', labelpad=10)
    ax.set_title('Translation Performance: BLEU vs. SacreBLEU comparison', fontsize=14, fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels([f"English -> {lang}" for lang in languages], fontsize=11, fontweight='bold')
    ax.legend(frameon=True, facecolor='#fbfbfb', edgecolor='#e2e8f0', loc='upper right')
    
    # Y-limit setting to leave room for labels
    max_val = max(max(bleu_scores), max(sacrebleu_scores))
    ax.set_ylim(0, min(100, max_val + 10))
    
    # Styling grids
    ax.grid(axis='y', linestyle=':', linewidth=0.8, color='#cbd5e1', zorder=0)
    ax.set_axisbelow(True)
    
    # Soft background color and borders
    ax.set_facecolor('#f8fafc')
    for spine in ["top", "right", "left", "bottom"]:
        ax.spines[spine].set_color('#cbd5e1')
        
    # Helper to add numbers on top of bars
    def add_labels(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.2f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 4),  # offset points
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=10, fontweight='semibold')
            
    add_labels(rects1)
    add_labels(rects2)
    
    plt.tight_layout()
    plt.savefig('bleu_comparison.png', dpi=300)
    plt.close()
    print("Saved comparison chart as bleu_comparison.png")


def main():
    # Make sure outputs folder is created (part of project structure requirements)
    os.makedirs("outputs", exist_ok=True)
    
    model_name = "facebook/nllb-200-distilled-600M"
    
    # Step 1: Load NLLB Model and Tokenizer
    tokenizer, model, device = load_model(model_name)
    
    # Step 2: Load FLORES-200 dataset
    dataset_dict = load_dataset()
    
    # Step 3: Run translations on 20 random samples
    translations = translate_dataset(dataset_dict, tokenizer, model, device)
    
    # Step 4: Evaluate translations
    scores = evaluate_translations(translations)
    
    # Step 5: Save results to CSVs
    save_results(translations, scores)
    
    # Step 6: Plot translation comparisons
    plot_scores(scores)
    
    print("\n" + "=" * 60)
    print("Multilingual Machine Translation Script Executed Successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
