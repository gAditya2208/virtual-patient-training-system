"""
Data processor for doctor-patient conversation scripts
"""
import os
import re
import json
import pandas as pd
from pathlib import Path
from typing import List, Dict, Tuple
from docx import Document
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ConversationProcessor:
    """Process doctor-patient conversation scripts"""
    
    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self.conversations = []
        self.personas = {}
        
    def process_all_scripts(self) -> Dict:
        """Process all conversation scripts and extract personas"""
        
        # Process each script split directory
        for split_dir in self.data_dir.iterdir():
            if split_dir.is_dir():
                logger.info(f"Processing directory: {split_dir.name}")
                self._process_split_directory(split_dir)
        
        # Analyze personas
        self._analyze_personas()
        
        return {
            'conversations': self.conversations,
            'personas': self.personas,
            'total_conversations': len(self.conversations)
        }
    
    def _process_split_directory(self, split_dir: Path):
        """Process all scripts in a split directory"""
        for script_file in split_dir.glob("*.docx"):
            try:
                conversation = self._process_script(script_file)
                if conversation:
                    self.conversations.append(conversation)
            except Exception as e:
                logger.error(f"Error processing {script_file}: {str(e)}")
    
    def _process_script(self, script_file: Path) -> Dict:
        """Process a single conversation script"""
        try:
            doc = Document(script_file)
            text = "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
            
            # Extract conversation data
            conversation = self._extract_conversation(text, script_file.name)
            return conversation
            
        except Exception as e:
            logger.error(f"Error reading {script_file}: {str(e)}")
            return None
    
    def _extract_conversation(self, text: str, filename: str) -> Dict:
        """Extract conversation structure from text"""
        
        # Split into lines and clean
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        
        # Identify speaker patterns
        doctor_patterns = [
            r'^Doctor:',
            r'^Dr\.',
            r'^Physician:',
            r'^MD:',
            r'^Nurse:'
        ]
        
        patient_patterns = [
            r'^Patient:',
            r'^Pt\.',
            r'^Client:',
            r'^Person:'
        ]
        
        conversation = {
            'filename': filename,
            'turns': [],
            'patient_persona': self._infer_persona_from_filename(filename),
            'conversation_type': 'medical_consultation'
        }
        
        current_speaker = None
        current_text = ""
        
        for line in lines:
            # Check if this is a speaker line
            is_doctor = any(re.match(pattern, line, re.IGNORECASE) for pattern in doctor_patterns)
            is_patient = any(re.match(pattern, line, re.IGNORECASE) for pattern in patient_patterns)
            
            if is_doctor or is_patient:
                # Save previous turn
                if current_speaker and current_text:
                    conversation['turns'].append({
                        'speaker': current_speaker,
                        'text': current_text.strip(),
                        'turn_number': len(conversation['turns']) + 1
                    })
                
                # Start new turn
                current_speaker = 'doctor' if is_doctor else 'patient'
                current_text = re.sub(r'^(Doctor|Dr\.|Physician|MD|Nurse|Patient|Pt\.|Client|Person):\s*', '', line, flags=re.IGNORECASE)
            else:
                # Continue current turn
                if current_speaker:
                    current_text += " " + line
        
        # Add final turn
        if current_speaker and current_text:
            conversation['turns'].append({
                'speaker': current_speaker,
                'text': current_text.strip(),
                'turn_number': len(conversation['turns']) + 1
            })
        
        return conversation
    
    def _infer_persona_from_filename(self, filename: str) -> str:
        """Infer patient persona from filename"""
        filename_lower = filename.lower()
        
        # Common persona indicators in filenames
        if 'g' in filename_lower:
            return 'anxious'  # Assuming 'g' files are anxious patients
        elif 'b' in filename_lower:
            return 'calm'     # Assuming 'b' files are calm patients
        else:
            return 'neutral'
    
    def _analyze_personas(self):
        """Analyze and categorize patient personas"""
        persona_data = {}
        
        for conversation in self.conversations:
            persona = conversation['patient_persona']
            if persona not in persona_data:
                persona_data[persona] = {
                    'conversations': [],
                    'total_turns': 0,
                    'avg_turn_length': 0,
                    'common_phrases': [],
                    'emotional_indicators': []
                }
            
            persona_data[persona]['conversations'].append(conversation)
            persona_data[persona]['total_turns'] += len(conversation['turns'])
            
            # Analyze patient turns
            patient_turns = [turn for turn in conversation['turns'] if turn['speaker'] == 'patient']
            for turn in patient_turns:
                self._analyze_turn_for_persona(turn, persona_data[persona])
        
        # Calculate averages
        for persona, data in persona_data.items():
            if data['conversations']:
                data['avg_turn_length'] = data['total_turns'] / len(data['conversations'])
        
        self.personas = persona_data
    
    def _analyze_turn_for_persona(self, turn: Dict, persona_data: Dict):
        """Analyze a patient turn for persona characteristics"""
        text = turn['text'].lower()
        
        # Emotional indicators
        emotional_words = {
            'anxious': ['worried', 'nervous', 'scared', 'afraid', 'anxious', 'panic', 'fear'],
            'calm': ['fine', 'okay', 'good', 'well', 'comfortable', 'relaxed'],
            'angry': ['angry', 'mad', 'furious', 'irritated', 'frustrated'],
            'sad': ['sad', 'depressed', 'down', 'upset', 'crying']
        }
        
        for emotion, words in emotional_words.items():
            if any(word in text for word in words):
                if emotion not in persona_data['emotional_indicators']:
                    persona_data['emotional_indicators'].append(emotion)
    
    def save_processed_data(self, output_file: str):
        """Save processed data to JSON file"""
        data = {
            'conversations': self.conversations,
            'personas': self.personas,
            'total_conversations': len(self.conversations)
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Processed data saved to {output_file}")
    
    def create_training_data(self) -> List[Dict]:
        """Create training data for fine-tuning"""
        training_data = []
        
        for conversation in self.conversations:
            persona = conversation['patient_persona']
            
            # Create training examples
            for i, turn in enumerate(conversation['turns']):
                if turn['speaker'] == 'patient':
                    # Get context (previous turns)
                    context = []
                    for j in range(max(0, i-3), i):
                        context.append(conversation['turns'][j])
                    
                    training_example = {
                        'persona': persona,
                        'context': context,
                        'patient_response': turn['text'],
                        'conversation_id': conversation['filename'],
                        'turn_number': turn['turn_number']
                    }
                    
                    training_data.append(training_example)
        
        return training_data
    
    def get_persona_statistics(self) -> Dict:
        """Get statistics about personas"""
        stats = {}
        
        for persona, data in self.personas.items():
            stats[persona] = {
                'conversation_count': len(data['conversations']),
                'total_turns': data['total_turns'],
                'avg_turn_length': data['avg_turn_length'],
                'emotional_indicators': data['emotional_indicators']
            }
        
        return stats


def main():
    """Main function to process all conversation scripts"""
    data_dir = "../Task 3 - VR System/Script Splits"
    processor = ConversationProcessor(data_dir)
    
    # Process all scripts
    logger.info("Starting conversation processing...")
    data = processor.process_all_scripts()
    
    # Save processed data
    processor.save_processed_data("processed_conversations.json")
    
    # Create training data
    training_data = processor.create_training_data()
    with open("training_data.json", 'w', encoding='utf-8') as f:
        json.dump(training_data, f, indent=2, ensure_ascii=False)
    
    # Print statistics
    stats = processor.get_persona_statistics()
    print("\nPersona Statistics:")
    for persona, stat in stats.items():
        print(f"\n{persona.upper()}:")
        print(f"  Conversations: {stat['conversation_count']}")
        print(f"  Total turns: {stat['total_turns']}")
        print(f"  Avg turn length: {stat['avg_turn_length']:.2f}")
        print(f"  Emotional indicators: {', '.join(stat['emotional_indicators'])}")
    
    print(f"\nTotal conversations processed: {data['total_conversations']}")
    print(f"Training examples created: {len(training_data)}")


if __name__ == "__main__":
    main()
