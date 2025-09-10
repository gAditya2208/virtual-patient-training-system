"""
Inference system for virtual patient personas
"""
import json
import torch
import logging
from pathlib import Path
from typing import List, Dict, Optional
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import random

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VirtualPatientInference:
    """Inference system for generating patient responses"""
    
    def __init__(self, models_dir: str = "./models"):
        self.models_dir = Path(models_dir)
        self.persona_models = {}
        self.persona_descriptions = {
            'anxious': {
                'description': 'Anxious and worried patient who asks many questions and expresses concern',
                'characteristics': ['worried', 'nervous', 'asks questions', 'seeks reassurance'],
                'speech_patterns': ['I\'m worried about...', 'What if...', 'I\'m scared that...', 'Is this normal?']
            },
            'calm': {
                'description': 'Calm and composed patient who is cooperative and understanding',
                'characteristics': ['cooperative', 'understanding', 'patient', 'trusting'],
                'speech_patterns': ['I understand', 'That makes sense', 'I\'m fine with that', 'Thank you']
            },
            'neutral': {
                'description': 'Neutral patient who responds matter-of-factly',
                'characteristics': ['matter-of-fact', 'direct', 'straightforward'],
                'speech_patterns': ['Okay', 'I see', 'Right', 'Understood']
            }
        }
    
    def load_persona_models(self):
        """Load all fine-tuned persona models"""
        for persona_dir in self.models_dir.iterdir():
            if persona_dir.is_dir():
                persona = persona_dir.name
                logger.info(f"Loading model for persona: {persona}")
                
                try:
                    # Load tokenizer
                    tokenizer = AutoTokenizer.from_pretrained(persona_dir)
                    if tokenizer.pad_token is None:
                        tokenizer.pad_token = tokenizer.eos_token
                    
                    # Load base model
                    base_model = AutoModelForCausalLM.from_pretrained(
                        "microsoft/DialoGPT-small",
                        torch_dtype=torch.float16,
                        device_map="auto"
                    )
                    
                    # Load LoRA model
                    model = PeftModel.from_pretrained(base_model, persona_dir)
                    
                    self.persona_models[persona] = {
                        'model': model,
                        'tokenizer': tokenizer
                    }
                    
                    logger.info(f"Model loaded successfully for persona: {persona}")
                    
                except Exception as e:
                    logger.error(f"Error loading model for persona {persona}: {str(e)}")
    
    def generate_patient_response(self, persona: str, doctor_input: str, 
                                conversation_history: List[Dict] = None, 
                                max_length: int = 100) -> str:
        """Generate patient response for a given persona"""
        
        if persona not in self.persona_models:
            raise ValueError(f"No model found for persona: {persona}")
        
        model_info = self.persona_models[persona]
        model = model_info['model']
        tokenizer = model_info['tokenizer']
        
        # Build context
        context = self._build_context(doctor_input, conversation_history)
        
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
                eos_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.1
            )
        
        # Decode response
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract only the patient response
        if "Patient:" in response:
            response = response.split("Patient:")[-1].strip()
        
        # Clean up response
        response = self._clean_response(response)
        
        return response
    
    def _build_context(self, doctor_input: str, conversation_history: List[Dict] = None) -> str:
        """Build conversation context"""
        context_parts = []
        
        # Add conversation history
        if conversation_history:
            for turn in conversation_history[-5:]:  # Last 5 turns
                speaker = "Doctor" if turn['speaker'] == 'doctor' else "Patient"
                context_parts.append(f"{speaker}: {turn['text']}")
        
        # Add current doctor input
        context_parts.append(f"Doctor: {doctor_input}")
        
        return "\n".join(context_parts)
    
    def _clean_response(self, response: str) -> str:
        """Clean and format the generated response"""
        # Remove any remaining context
        if "Doctor:" in response:
            response = response.split("Doctor:")[0].strip()
        
        # Remove special tokens
        response = response.replace("<|endoftext|>", "").strip()
        
        # Ensure it ends with proper punctuation
        if response and not response.endswith(('.', '!', '?')):
            response += "."
        
        return response
    
    def get_available_personas(self) -> List[str]:
        """Get list of available personas"""
        return list(self.persona_models.keys())
    
    def get_persona_description(self, persona: str) -> Dict:
        """Get description of a persona"""
        return self.persona_descriptions.get(persona, {})
    
    def simulate_conversation(self, persona: str, initial_doctor_input: str, 
                            num_turns: int = 5) -> List[Dict]:
        """Simulate a conversation with a virtual patient"""
        conversation = []
        
        # Add initial doctor input
        conversation.append({
            'speaker': 'doctor',
            'text': initial_doctor_input,
            'turn_number': 1
        })
        
        # Generate patient responses
        for turn in range(2, num_turns + 1):
            # Generate patient response
            patient_response = self.generate_patient_response(
                persona, 
                conversation[-1]['text'], 
                conversation[:-1]
            )
            
            conversation.append({
                'speaker': 'patient',
                'text': patient_response,
                'turn_number': turn
            })
            
            # Generate doctor response (simplified)
            doctor_response = self._generate_doctor_response(patient_response)
            conversation.append({
                'speaker': 'doctor',
                'text': doctor_response,
                'turn_number': turn + 1
            })
        
        return conversation
    
    def _generate_doctor_response(self, patient_input: str) -> str:
        """Generate a simple doctor response (for simulation)"""
        # Simple rule-based doctor responses
        responses = [
            "I understand your concern. Can you tell me more about that?",
            "That's helpful information. How long have you been experiencing this?",
            "I see. Let me ask you a few more questions to better understand your situation.",
            "Thank you for sharing that with me. Can you describe the symptoms in more detail?",
            "I appreciate you being open with me. What would you like to know about your condition?"
        ]
        
        return random.choice(responses)
    
    def evaluate_persona_consistency(self, persona: str, responses: List[str]) -> Dict:
        """Evaluate how consistent responses are with the persona"""
        persona_info = self.persona_descriptions.get(persona, {})
        characteristics = persona_info.get('characteristics', [])
        
        consistency_score = 0
        total_checks = len(characteristics)
        
        for response in responses:
            response_lower = response.lower()
            for characteristic in characteristics:
                if characteristic in response_lower:
                    consistency_score += 1
        
        consistency_percentage = (consistency_score / (total_checks * len(responses))) * 100
        
        return {
            'persona': persona,
            'consistency_score': consistency_percentage,
            'characteristics_found': characteristics,
            'total_responses': len(responses)
        }


def main():
    """Main function for testing inference"""
    # Initialize inference system
    inference = VirtualPatientInference()
    
    # Load models
    inference.load_persona_models()
    
    # Test with different personas
    personas = inference.get_available_personas()
    
    for persona in personas:
        print(f"\n=== Testing Persona: {persona.upper()} ===")
        
        # Generate a response
        doctor_input = "Hello, I'm Dr. Smith. How are you feeling today?"
        response = inference.generate_patient_response(persona, doctor_input)
        
        print(f"Doctor: {doctor_input}")
        print(f"Patient ({persona}): {response}")
        
        # Simulate a conversation
        print(f"\n--- Simulated Conversation ---")
        conversation = inference.simulate_conversation(persona, doctor_input, 3)
        
        for turn in conversation:
            speaker = turn['speaker'].title()
            print(f"{speaker}: {turn['text']}")


if __name__ == "__main__":
    main()
