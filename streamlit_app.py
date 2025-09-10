"""
Streamlit UI for Virtual Patient System
"""
import streamlit as st
import json
import random
from pathlib import Path
from typing import List, Dict
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Import inference system
try:
    from inference_system import VirtualPatientInference
except ImportError:
    st.error("Inference system not available. Please ensure all dependencies are installed.")
    st.stop()


def initialize_session_state():
    """Initialize session state variables"""
    if 'conversation_history' not in st.session_state:
        st.session_state.conversation_history = []
    
    if 'current_persona' not in st.session_state:
        st.session_state.current_persona = 'anxious'
    
    if 'inference_system' not in st.session_state:
        st.session_state.inference_system = None


def load_inference_system():
    """Load the inference system"""
    if st.session_state.inference_system is None:
        with st.spinner("Loading virtual patient models..."):
            try:
                inference = VirtualPatientInference()
                inference.load_persona_models()
                st.session_state.inference_system = inference
                st.success("Models loaded successfully!")
            except Exception as e:
                st.error(f"Error loading models: {str(e)}")
                return None
    return st.session_state.inference_system


def main():
    """Main Streamlit application"""
    st.set_page_config(
        page_title="Virtual Patient System",
        page_icon="🏥",
        layout="wide"
    )
    
    # Initialize session state
    initialize_session_state()
    
    # Custom CSS
    st.markdown("""
    <style>
    .main-header {
        text-align: center;
        color: #2E86AB;
        font-size: 2.5em;
        margin-bottom: 1em;
    }
    .persona-card {
        background-color: #f8f9fa;
        padding: 1em;
        border-radius: 0.5em;
        border-left: 4px solid #2E86AB;
        margin: 1em 0;
    }
    .doctor-message {
        background-color: #e3f2fd;
        padding: 1em;
        margin: 0.5em 0;
        border-radius: 0.5em;
        margin-left: 2em;
    }
    .patient-message {
        background-color: #f3e5f5;
        padding: 1em;
        margin: 0.5em 0;
        border-radius: 0.5em;
        margin-right: 2em;
    }
    .persona-indicator {
        display: inline-block;
        padding: 0.25em 0.5em;
        background-color: #2E86AB;
        color: white;
        border-radius: 0.25em;
        font-size: 0.8em;
        margin-left: 0.5em;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Header
    st.markdown('<h1 class="main-header">🏥 Virtual Patient Training System</h1>', unsafe_allow_html=True)
    st.markdown("""
    <div class="persona-card">
        <h3>Welcome to the Virtual Patient System</h3>
        <p>This system allows medical students to practice with virtual patients that exhibit different personalities and communication styles. 
        Choose a patient persona and start a conversation to practice your medical communication skills.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Load inference system
    inference = load_inference_system()
    if inference is None:
        st.stop()
    
    # Sidebar for persona selection
    with st.sidebar:
        st.header("🎭 Patient Personas")
        
        # Get available personas
        personas = inference.get_available_personas()
        
        if not personas:
            st.error("No persona models available. Please run the fine-tuning process first.")
            st.stop()
        
        # Persona selection
        selected_persona = st.selectbox(
            "Select Patient Persona:",
            personas,
            index=personas.index(st.session_state.current_persona) if st.session_state.current_persona in personas else 0
        )
        
        # Update current persona
        if selected_persona != st.session_state.current_persona:
            st.session_state.current_persona = selected_persona
            st.session_state.conversation_history = []
            st.rerun()
        
        # Display persona description
        persona_info = inference.get_persona_description(selected_persona)
        if persona_info:
            st.markdown(f"**{selected_persona.title()} Patient:**")
            st.write(persona_info.get('description', 'No description available'))
            
            if 'characteristics' in persona_info:
                st.markdown("**Characteristics:**")
                for char in persona_info['characteristics']:
                    st.write(f"• {char}")
        
        # Quick actions
        st.markdown("---")
        st.subheader("Quick Actions")
        
        if st.button("Clear Conversation", type="secondary"):
            st.session_state.conversation_history = []
            st.rerun()
        
        if st.button("Generate Sample Response", type="secondary"):
            sample_input = "How are you feeling today?"
            response = inference.generate_patient_response(
                selected_persona, 
                sample_input, 
                st.session_state.conversation_history
            )
            st.session_state.conversation_history.append({
                'speaker': 'doctor',
                'text': sample_input,
                'turn_number': len(st.session_state.conversation_history) + 1
            })
            st.session_state.conversation_history.append({
                'speaker': 'patient',
                'text': response,
                'turn_number': len(st.session_state.conversation_history) + 1
            })
            st.rerun()
        
        # System status
        st.markdown("---")
        st.subheader("System Status")
        st.success("✅ Models Loaded")
        st.info(f"📊 {len(personas)} Personas Available")
    
    # Main chat interface
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.subheader(f"💬 Conversation with {selected_persona.title()} Patient")
        
        # Display conversation history
        for turn in st.session_state.conversation_history:
            if turn['speaker'] == 'doctor':
                st.markdown(f"""
                <div class="doctor-message">
                    <strong>Doctor:</strong> {turn['text']}
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="patient-message">
                    <strong>Patient <span class="persona-indicator">{selected_persona}</span>:</strong> {turn['text']}
                </div>
                """, unsafe_allow_html=True)
        
        # Chat input
        user_input = st.text_input(
            "Type your message as the doctor...",
            key="doctor_input",
            placeholder="Ask the patient about their symptoms, concerns, or how they're feeling..."
        )
        
        if st.button("Send", type="primary") or user_input:
            if user_input:
                # Add doctor message
                st.session_state.conversation_history.append({
                    'speaker': 'doctor',
                    'text': user_input,
                    'turn_number': len(st.session_state.conversation_history) + 1
                })
                
                # Generate patient response
                with st.spinner("Patient is thinking..."):
                    try:
                        patient_response = inference.generate_patient_response(
                            selected_persona,
                            user_input,
                            st.session_state.conversation_history[:-1]  # Exclude current doctor input
                        )
                        
                        # Add patient response
                        st.session_state.conversation_history.append({
                            'speaker': 'patient',
                            'text': patient_response,
                            'turn_number': len(st.session_state.conversation_history) + 1
                        })
                        
                    except Exception as e:
                        st.error(f"Error generating response: {str(e)}")
                        st.session_state.conversation_history.append({
                            'speaker': 'patient',
                            'text': "I'm sorry, I'm having trouble responding right now.",
                            'turn_number': len(st.session_state.conversation_history) + 1
                        })
                
                # Clear input
                st.session_state.doctor_input = ""
                st.rerun()
    
    with col2:
        st.subheader("📋 Quick Prompts")
        
        quick_prompts = [
            "How are you feeling today?",
            "Can you describe your symptoms?",
            "When did this start?",
            "Have you taken any medication?",
            "Do you have any allergies?",
            "How is your sleep?",
            "Are you experiencing any pain?",
            "What brings you in today?"
        ]
        
        for prompt in quick_prompts:
            if st.button(prompt, key=f"prompt_{prompt[:20]}"):
                # Add doctor message
                st.session_state.conversation_history.append({
                    'speaker': 'doctor',
                    'text': prompt,
                    'turn_number': len(st.session_state.conversation_history) + 1
                })
                
                # Generate patient response
                with st.spinner("Patient is thinking..."):
                    try:
                        patient_response = inference.generate_patient_response(
                            selected_persona,
                            prompt,
                            st.session_state.conversation_history[:-1]
                        )
                        
                        # Add patient response
                        st.session_state.conversation_history.append({
                            'speaker': 'patient',
                            'text': patient_response,
                            'turn_number': len(st.session_state.conversation_history) + 1
                        })
                        
                    except Exception as e:
                        st.error(f"Error generating response: {str(e)}")
                        st.session_state.conversation_history.append({
                            'speaker': 'patient',
                            'text': "I'm sorry, I'm having trouble responding right now.",
                            'turn_number': len(st.session_state.conversation_history) + 1
                        })
                
                st.rerun()
        
        # Conversation statistics
        if st.session_state.conversation_history:
            st.markdown("---")
            st.subheader("📊 Conversation Stats")
            
            doctor_turns = len([t for t in st.session_state.conversation_history if t['speaker'] == 'doctor'])
            patient_turns = len([t for t in st.session_state.conversation_history if t['speaker'] == 'patient'])
            
            st.metric("Doctor Messages", doctor_turns)
            st.metric("Patient Messages", patient_turns)
            st.metric("Total Turns", len(st.session_state.conversation_history))
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; font-size: 0.9em;">
        <p>🏥 Virtual Patient Training System | Powered by AI</p>
        <p>Medical Education Technology | Practice with Different Patient Personas</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
