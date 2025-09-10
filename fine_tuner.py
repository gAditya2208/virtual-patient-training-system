"""
Fine-tuning system for virtual patient personas
"""
import json
import torch
import logging
from pathlib import Path
from typing import List, Dict, Optional
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, 
    TrainingArguments, Trainer, DataCollatorForLanguageModeling,
    BitsAndBytesConfig
)
from datasets import Dataset
from peft import LoraConfig, get_peft_model, TaskType
import numpy as np
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VirtualPatientFineTuner:
    """Fine-tune models for different patient personas"""
    
    def __init__(self, model_name: str = "microsoft/DialoGPT-small", use_quantization: bool = True):
        self.model_name = model_name
        self.use_quantization = use_quantization
        self.tokenizer = None
        self.model = None
        self.persona_models = {}
        
    def load_model_and_tokenizer(self):
        """Load the base model and tokenizer"""
        logger.info(f"Loading model: {self.model_name}")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Configure quantization if enabled
        quantization_config = None
        if self.use_quantization:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
        
        # Load model
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            quantization_config=quantization_config,
            torch_dtype=torch.float16 if self.use_quantization else torch.float32,
            device_map="auto"
        )
        
        logger.info("Model and tokenizer loaded successfully")
    
    def prepare_training_data(self, training_data: List[Dict]) -> Dict[str, Dataset]:
        """Prepare training data for each persona"""
        persona_datasets = {}
        
        # Group data by persona
        persona_data = {}
        for example in training_data:
            persona = example['persona']
            if persona not in persona_data:
                persona_data[persona] = []
            persona_data[persona].append(example)
        
        # Create datasets for each persona
        for persona, examples in persona_data.items():
            logger.info(f"Preparing data for persona: {persona} ({len(examples)} examples)")
            
            # Format examples for training
            formatted_examples = self._format_examples_for_training(examples)
            
            # Split into train/validation
            train_examples, val_examples = train_test_split(
                formatted_examples, test_size=0.2, random_state=42
            )
            
            # Create datasets
            train_dataset = Dataset.from_list(train_examples)
            val_dataset = Dataset.from_list(val_examples)
            
            persona_datasets[persona] = {
                'train': train_dataset,
                'validation': val_dataset
            }
        
        return persona_datasets
    
    def _format_examples_for_training(self, examples: List[Dict]) -> List[Dict]:
        """Format examples for training"""
        formatted = []
        
        for example in examples:
            # Create context string
            context_parts = []
            for turn in example['context']:
                speaker = "Doctor" if turn['speaker'] == 'doctor' else "Patient"
                context_parts.append(f"{speaker}: {turn['text']}")
            
            context = "\n".join(context_parts)
            
            # Create training text
            training_text = f"{context}\nPatient: {example['patient_response']}"
            
            formatted.append({
                'text': training_text,
                'persona': example['persona']
            })
        
        return formatted
    
    def tokenize_dataset(self, dataset: Dataset) -> Dataset:
        """Tokenize dataset for training"""
        def tokenize_function(examples):
            return self.tokenizer(
                examples['text'],
                truncation=True,
                padding=True,
                max_length=512,
                return_tensors="pt"
            )
        
        return dataset.map(tokenize_function, batched=True)
    
    def setup_lora(self, model, persona: str) -> None:
        """Setup LoRA for efficient fine-tuning"""
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=16,
            lora_alpha=32,
            lora_dropout=0.1,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj"]
        )
        
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
        
        return model
    
    def fine_tune_persona(self, persona: str, train_dataset: Dataset, val_dataset: Dataset) -> None:
        """Fine-tune model for a specific persona"""
        logger.info(f"Fine-tuning model for persona: {persona}")
        
        # Tokenize datasets
        train_dataset = self.tokenize_dataset(train_dataset)
        val_dataset = self.tokenize_dataset(val_dataset)
        
        # Setup LoRA
        model = self.setup_lora(self.model, persona)
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=f"./models/{persona}",
            num_train_epochs=3,
            per_device_train_batch_size=4,
            per_device_eval_batch_size=4,
            warmup_steps=100,
            weight_decay=0.01,
            logging_dir=f"./logs/{persona}",
            logging_steps=10,
            evaluation_strategy="steps",
            eval_steps=100,
            save_steps=100,
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
        )
        
        # Data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False
        )
        
        # Trainer
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            data_collator=data_collator,
        )
        
        # Train
        trainer.train()
        
        # Save model
        trainer.save_model()
        self.tokenizer.save_pretrained(f"./models/{persona}")
        
        # Store model reference
        self.persona_models[persona] = {
            'model': model,
            'tokenizer': self.tokenizer
        }
        
        logger.info(f"Fine-tuning completed for persona: {persona}")
    
    def fine_tune_all_personas(self, persona_datasets: Dict[str, Dict]) -> None:
        """Fine-tune models for all personas"""
        for persona, datasets in persona_datasets.items():
            self.fine_tune_persona(
                persona, 
                datasets['train'], 
                datasets['validation']
            )
    
    def generate_response(self, persona: str, context: str, max_length: int = 100) -> str:
        """Generate patient response for a given persona"""
        if persona not in self.persona_models:
            raise ValueError(f"No model found for persona: {persona}")
        
        model_info = self.persona_models[persona]
        model = model_info['model']
        tokenizer = model_info['tokenizer']
        
        # Prepare input
        input_text = f"{context}\nPatient:"
        inputs = tokenizer.encode(input_text, return_tensors="pt")
        
        # Generate response
        with torch.no_grad():
            outputs = model.generate(
                inputs,
                max_length=inputs.shape[1] + max_length,
                num_return_sequences=1,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
        
        # Decode response
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract only the patient response
        if "Patient:" in response:
            response = response.split("Patient:")[-1].strip()
        
        return response
    
    def save_models(self, output_dir: str = "./models"):
        """Save all fine-tuned models"""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        for persona, model_info in self.persona_models.items():
            persona_dir = output_path / persona
            persona_dir.mkdir(exist_ok=True)
            
            # Save model and tokenizer
            model_info['model'].save_pretrained(persona_dir)
            model_info['tokenizer'].save_pretrained(persona_dir)
            
            logger.info(f"Model saved for persona: {persona}")


def main():
    """Main function for fine-tuning"""
    # Load training data
    with open("training_data.json", 'r', encoding='utf-8') as f:
        training_data = json.load(f)
    
    # Initialize fine-tuner
    fine_tuner = VirtualPatientFineTuner(
        model_name="microsoft/DialoGPT-small",
        use_quantization=True
    )
    
    # Load model and tokenizer
    fine_tuner.load_model_and_tokenizer()
    
    # Prepare training data
    persona_datasets = fine_tuner.prepare_training_data(training_data)
    
    # Fine-tune all personas
    fine_tuner.fine_tune_all_personas(persona_datasets)
    
    # Save models
    fine_tuner.save_models()
    
    logger.info("Fine-tuning completed for all personas")


if __name__ == "__main__":
    main()
