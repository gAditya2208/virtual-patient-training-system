"""
Main training script for Virtual Patient System
"""
import os
import json
import logging
from pathlib import Path
import argparse

from data_processor import ConversationProcessor
from fine_tuner import VirtualPatientFineTuner

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    """Main training pipeline"""
    parser = argparse.ArgumentParser(description="Train Virtual Patient Models")
    parser.add_argument("--data_dir", type=str, default="../Task 3 - VR System/Script Splits",
                       help="Directory containing conversation scripts")
    parser.add_argument("--model_name", type=str, default="microsoft/DialoGPT-small",
                       help="Base model name for fine-tuning")
    parser.add_argument("--use_quantization", action="store_true", default=True,
                       help="Use quantization for memory efficiency")
    parser.add_argument("--output_dir", type=str, default="./models",
                       help="Output directory for trained models")
    
    args = parser.parse_args()
    
    # Step 1: Process conversation data
    logger.info("Step 1: Processing conversation data...")
    processor = ConversationProcessor(args.data_dir)
    data = processor.process_all_scripts()
    
    # Save processed data
    processor.save_processed_data("processed_conversations.json")
    
    # Create training data
    training_data = processor.create_training_data()
    with open("training_data.json", 'w', encoding='utf-8') as f:
        json.dump(training_data, f, indent=2, ensure_ascii=False)
    
    # Print statistics
    stats = processor.get_persona_statistics()
    logger.info("Data processing completed!")
    for persona, stat in stats.items():
        logger.info(f"{persona.upper()}: {stat['conversation_count']} conversations, {stat['total_turns']} turns")
    
    # Step 2: Fine-tune models
    logger.info("Step 2: Fine-tuning models...")
    fine_tuner = VirtualPatientFineTuner(
        model_name=args.model_name,
        use_quantization=args.use_quantization
    )
    
    # Load model and tokenizer
    fine_tuner.load_model_and_tokenizer()
    
    # Prepare training data
    persona_datasets = fine_tuner.prepare_training_data(training_data)
    
    # Fine-tune all personas
    fine_tuner.fine_tune_all_personas(persona_datasets)
    
    # Save models
    fine_tuner.save_models(args.output_dir)
    
    logger.info("Training completed successfully!")
    logger.info(f"Models saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
