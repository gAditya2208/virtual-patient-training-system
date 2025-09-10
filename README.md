# Virtual Patient Training System

A comprehensive system for training and deploying virtual patients with different personas for medical education. This system uses fine-tuned language models to generate realistic patient responses in various emotional states and communication styles.

## Features

- **Multiple Patient Personas**: Anxious, calm, and neutral patient types
- **Fine-tuned Models**: Custom models trained on doctor-patient conversation data
- **Interactive Web Interface**: Streamlit-based UI for real-time conversations
- **Efficient Training**: LoRA fine-tuning for memory-efficient model training
- **Quantization Support**: 4-bit quantization for reduced memory usage
- **Conversation Simulation**: Full conversation simulation capabilities
- **Persona Consistency**: Evaluation tools for persona consistency

## Quick Start

### Prerequisites

- Python 3.8+
- CUDA-compatible GPU (recommended)
- 8GB+ RAM
- 10GB+ free disk space

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd Problem3-VirtualPatient
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # Linux/Mac
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Prepare data**
   - Ensure conversation scripts are in the correct directory structure
   - The system expects scripts in `../Task 3 - VR System/Script Splits/`

### Training Models

1. **Process conversation data**
   ```bash
   python data_processor.py
   ```

2. **Train all persona models**
   ```bash
   python train.py --data_dir "../Task 3 - VR System/Script Splits" --use_quantization
   ```

3. **Start the web interface**
   ```bash
   streamlit run streamlit_app.py
   ```

## Usage

### Web Interface

1. Open http://localhost:8501 in your browser
2. Select a patient persona from the sidebar
3. Start a conversation by typing as the doctor
4. The virtual patient will respond according to their persona
5. Use quick prompts for common medical questions

### Programmatic Usage

```python
from inference_system import VirtualPatientInference

# Initialize inference system
inference = VirtualPatientInference()
inference.load_persona_models()

# Generate patient response
response = inference.generate_patient_response(
    persona="anxious",
    doctor_input="How are you feeling today?",
    conversation_history=[]
)

print(f"Patient: {response}")
```

### Simulating Conversations

```python
# Simulate a full conversation
conversation = inference.simulate_conversation(
    persona="calm",
    initial_doctor_input="Hello, I'm Dr. Smith. How can I help you?",
    num_turns=5
)

for turn in conversation:
    print(f"{turn['speaker'].title()}: {turn['text']}")
```

## Architecture

### Components

1. **Data Processor**: Processes conversation scripts and extracts personas
2. **Fine Tuner**: Fine-tunes models for different patient personas
3. **Inference System**: Generates patient responses using trained models
4. **Web Interface**: Streamlit-based UI for interaction

### Patient Personas

#### Anxious Patient
- **Characteristics**: Worried, nervous, asks many questions
- **Speech Patterns**: "I'm worried about...", "What if...", "Is this normal?"
- **Use Case**: Training for handling anxious patients

#### Calm Patient
- **Characteristics**: Cooperative, understanding, patient
- **Speech Patterns**: "I understand", "That makes sense", "Thank you"
- **Use Case**: Training for routine consultations

#### Neutral Patient
- **Characteristics**: Matter-of-fact, direct, straightforward
- **Speech Patterns**: "Okay", "I see", "Right"
- **Use Case**: Training for general communication

### Model Architecture

- **Base Model**: Microsoft DialoGPT-small
- **Fine-tuning**: LoRA (Low-Rank Adaptation)
- **Quantization**: 4-bit quantization for efficiency
- **Context Length**: 512 tokens
- **Temperature**: 0.7 for natural responses

## Training Process

### Data Processing

1. **Script Parsing**: Extract conversations from DOCX files
2. **Speaker Identification**: Identify doctor and patient turns
3. **Persona Classification**: Classify patients by emotional state
4. **Data Formatting**: Format for training

### Fine-tuning

1. **Model Loading**: Load base DialoGPT model
2. **LoRA Setup**: Configure Low-Rank Adaptation
3. **Training**: Fine-tune for each persona
4. **Evaluation**: Validate model performance
5. **Saving**: Save trained models

### Training Parameters

```python
training_args = TrainingArguments(
    output_dir="./models/{persona}",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    warmup_steps=100,
    weight_decay=0.01,
    learning_rate=5e-5,
    evaluation_strategy="steps",
    eval_steps=100,
    save_steps=100,
    load_best_model_at_end=True,
)
```

## Configuration

### Environment Variables

```env
# Model Configuration
MODEL_NAME=microsoft/DialoGPT-small
USE_QUANTIZATION=True
MAX_LENGTH=512
TEMPERATURE=0.7

# Training Configuration
NUM_EPOCHS=3
BATCH_SIZE=4
LEARNING_RATE=5e-5
WARMUP_STEPS=100

# Data Configuration
DATA_DIR=../Task 3 - VR System/Script Splits
OUTPUT_DIR=./models
```

### Model Settings

- **Base Model**: Can be changed to other dialogue models
- **Quantization**: Disable for better quality, enable for memory efficiency
- **Context Length**: Adjust based on conversation complexity
- **Temperature**: Higher for more creative responses, lower for more focused

## Performance

### Memory Usage

- **Without Quantization**: ~6GB GPU memory
- **With 4-bit Quantization**: ~2GB GPU memory
- **CPU Mode**: ~4GB RAM

### Response Quality

- **Coherence**: High consistency with persona characteristics
- **Relevance**: Contextually appropriate responses
- **Diversity**: Varied responses for similar inputs
- **Speed**: <2 seconds per response

### Training Time

- **Data Processing**: 5-10 minutes
- **Model Training**: 30-60 minutes per persona
- **Total Time**: 2-4 hours for all personas

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   - Enable quantization: `--use_quantization`
   - Reduce batch size in training arguments
   - Use CPU mode if no GPU available

2. **Model Loading Errors**
   - Ensure models are properly trained
   - Check file paths and permissions
   - Verify model compatibility

3. **Poor Response Quality**
   - Increase training epochs
   - Adjust temperature parameter
   - Check data quality and preprocessing

4. **Data Processing Errors**
   - Verify DOCX file format
   - Check file permissions
   - Ensure proper directory structure

### Debug Mode

Enable debug logging:
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## Evaluation

### Persona Consistency

The system includes tools to evaluate how well responses match persona characteristics:

```python
# Evaluate persona consistency
responses = ["I'm worried about the results", "What if it's serious?"]
evaluation = inference.evaluate_persona_consistency("anxious", responses)
print(f"Consistency: {evaluation['consistency_score']:.2f}%")
```

### Metrics

- **Consistency Score**: Percentage of responses matching persona characteristics
- **Response Length**: Average length of generated responses
- **Diversity**: Variety in response patterns
- **Relevance**: Contextual appropriateness

## Production Deployment

### Requirements

- Python 3.8+
- CUDA-compatible GPU (recommended)
- 8GB+ RAM
- Docker (optional)

### Docker Deployment

```dockerfile
FROM python:3.9-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

### Scaling

- **Multiple GPUs**: Use model parallelism for larger models
- **Load Balancing**: Deploy multiple instances behind a load balancer
- **Caching**: Cache frequently used responses
- **Batch Processing**: Process multiple conversations simultaneously

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License.

## Support

For issues and questions:
- Create an issue in the repository
- Check the troubleshooting section
- Review the training logs for errors

## Future Improvements

- **More Personas**: Add additional patient types (angry, confused, etc.)
- **Multilingual Support**: Support for multiple languages
- **Voice Integration**: Add text-to-speech capabilities
- **Advanced Evaluation**: More sophisticated evaluation metrics
- **Real-time Training**: Online learning capabilities
