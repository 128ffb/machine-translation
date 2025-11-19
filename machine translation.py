import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from torch.utils.data import Dataset, DataLoader
import warnings
warnings.filterwarnings('ignore')

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ============================================================================
# 1. LOAD PRE-TRAINED MODEL
# ============================================================================

# Helsinki-NLP provides excellent translation models
MODEL_NAME = "Helsinki-NLP/opus-mt-zh-en"  # Chinese to English

print(f"\nLoading pre-trained model: {MODEL_NAME}")
print("This may take a moment on first run...")

# Using AutoTokenizer and AutoModel (more flexible)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
model = model.to(device)
model.eval()

print("✓ Model loaded successfully!")

# ============================================================================
# 2. SIMPLE TRANSLATION FUNCTION
# ============================================================================

def translate(text, model, tokenizer, device):
    """
    Translate a single sentence from Chinese to English
    """
    # Tokenize
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # Generate translation
    with torch.no_grad():
        translated = model.generate(**inputs)
    
    # Decode
    translation = tokenizer.decode(translated[0], skip_special_tokens=True)
    return translation

# ============================================================================
# 3. BATCH TRANSLATION FUNCTION
# ============================================================================

def translate_batch(texts, model, tokenizer, device, batch_size=8):
    """
    Translate multiple sentences efficiently in batches
    """
    translations = []
    
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        
        # Tokenize batch
        inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=512)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Generate translations
        with torch.no_grad():
            translated = model.generate(**inputs)
        
        # Decode all translations in batch
        batch_translations = [tokenizer.decode(t, skip_special_tokens=True) for t in translated]
        translations.extend(batch_translations)
    
    return translations

# ============================================================================
# 4. TEST SINGLE TRANSLATIONS
# ============================================================================

print("\n" + "="*60)
print("TESTING SINGLE TRANSLATIONS")
print("="*60)

test_sentences = [
    "我爱你",
    "早上好！你今天怎么样？",
    "这是一本关于人工智能的非常有趣的书。",
    "我明天去学校。",
    "他是我多年来最好的朋友。",
    "今天天气非常好，阳光明媚。",
    "我想点一杯咖啡。",
    "猫坐在桌子上。",
]

for chinese_text in test_sentences:
    english_text = translate(chinese_text, model, tokenizer, device)
    print(f"\nChinese: {chinese_text}")
    print(f"English: {english_text}")

# ============================================================================
# 5. TEST BATCH TRANSLATION
# ============================================================================

print("\n" + "="*60)
print("TESTING BATCH TRANSLATION")
print("="*60)

batch_chinese = [
    "这台电脑非常快。",
    "我喜欢吃披萨。",
    "太阳照得很亮。",
    "我们在学校学中文。",
    "这辆车是红色的，很新。"
]

batch_english = translate_batch(batch_chinese, model, tokenizer, device, batch_size=3)

print("\nBatch translation results:")
for i, (chi, eng) in enumerate(zip(batch_chinese, batch_english), 1):
    print(f"\n{i}. Chinese: {chi}")
    print(f"   English: {eng}")

# ============================================================================
# 6. TRANSLATION DATASET FOR FINE-TUNING (OPTIONAL)
# ============================================================================

class TranslationDataset(Dataset):
    """
    Dataset class for translation - useful if you want to fine-tune
    """
    def __init__(self, source_texts, target_texts, tokenizer, max_length=128):
        self.source_texts = source_texts
        self.target_texts = target_texts
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.source_texts)
    
    def __getitem__(self, idx):
        source = self.source_texts[idx]
        target = self.target_texts[idx]
        
        # Tokenize source
        source_encoding = self.tokenizer(
            source,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        # Tokenize target
        target_encoding = self.tokenizer(
            target,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': source_encoding['input_ids'].flatten(),
            'attention_mask': source_encoding['attention_mask'].flatten(),
            'labels': target_encoding['input_ids'].flatten()
        }

# ============================================================================
# 7. ADVANCED GENERATION WITH BEAM SEARCH
# ============================================================================

def translate_with_beam_search(text, model, tokenizer, device, num_beams=5, num_return_sequences=1):
    """
    Translate with beam search for potentially better quality
    """
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        translated = model.generate(
            **inputs,
            num_beams=num_beams,
            num_return_sequences=num_return_sequences,
            early_stopping=True,
            max_length=512
        )
    
    translations = [tokenizer.decode(t, skip_special_tokens=True) for t in translated]
    return translations

print("\n" + "="*60)
print("TESTING BEAM SEARCH TRANSLATION")
print("="*60)

complex_sentence = "在现代软件开发中实现机器学习需要数学和编程方面的广泛知识。"

print(f"\nChinese: {complex_sentence}")
print("\nGenerating 3 translation candidates with beam search...")

beam_translations = translate_with_beam_search(
    complex_sentence, 
    model, 
    tokenizer, 
    device, 
    num_beams=5, 
    num_return_sequences=3
)

for i, translation in enumerate(beam_translations, 1):
    print(f"\n{i}. {translation}")

# ============================================================================
# 8. INTERACTIVE TRANSLATION
# ============================================================================

print("\n" + "="*60)
print("INTERACTIVE TRANSLATION MODE")
print("="*60)
print("Enter Chinese sentences to translate (or 'quit' to exit)")
print("-"*60)

while True:
    chinese_input = input("\nChinese (中文): ").strip()
    
    if chinese_input.lower() in ['quit', 'exit', 'q', '退出']:
        print("\n✓ Exiting translator. 再见！")
        break
    
    if not chinese_input:
        print("Please enter some text to translate.")
        continue
    
    try:
        english_output = translate(chinese_input, model, tokenizer, device)
        print(f"English: {english_output}")
    except Exception as e:
        print(f"Error translating: {e}")
        print("Please try again.")

# ============================================================================
# 9. AVAILABLE TRANSLATION MODELS
# ============================================================================

print("\n" + "="*60)
print("OTHER AVAILABLE TRANSLATION MODELS")
print("="*60)

other_models = {
    "Chinese → English": "Helsinki-NLP/opus-mt-zh-en",
    "English → Chinese": "Helsinki-NLP/opus-mt-en-zh",
    "German → English": "Helsinki-NLP/opus-mt-de-en",
    "French → English": "Helsinki-NLP/opus-mt-fr-en",
    "Spanish → English": "Helsinki-NLP/opus-mt-es-en",
    "Japanese → English": "Helsinki-NLP/opus-mt-ja-en",
    "Multi-language (50+)": "facebook/mbart-large-50-many-to-many-mmt",
    "Multi-language (100)": "facebook/nllb-200-distilled-600M",
}

print("\nTo use a different model, simply change MODEL_NAME:")
for lang_pair, model_name in other_models.items():
    print(f"  {lang_pair:20s} → {model_name}")

print("\n" + "="*60)
print("TRANSLATION COMPLETE!")
print("="*60)