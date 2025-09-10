import streamlit as st
import torch
from transformers import BertTokenizer, BertForSequenceClassification
import numpy as np
import random
import json
import pickle
from PIL import Image

# Set page configuration
st.set_page_config(
    page_title="College Inquiry Chatbot",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load the model, tokenizer, and label encoder
@st.cache_resource
def load_model():
    model = BertForSequenceClassification.from_pretrained('college_chatbot_bert')
    tokenizer = BertTokenizer.from_pretrained('college_chatbot_bert')
    
    with open('label_encoderssss.pkl', 'rb') as f:
        label_encoder = pickle.load(f)
    
    with open('intents.json', 'r') as f:
        intents_data = json.load(f)
    
    return model, tokenizer, label_encoder, intents_data

model, tokenizer, label_encoder, intents_data = load_model()

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Function to predict intent
def predict_intent(text):
    # Tokenize the input text
    encoded_dict = tokenizer.encode_plus(
                        text,
                        add_special_tokens=True,
                        max_length=64,
                        pad_to_max_length=True,
                        return_attention_mask=True,
                        return_tensors='pt',
                   )
    
    # Move tensors to the appropriate device
    input_ids = encoded_dict['input_ids'].to(device)
    attention_mask = encoded_dict['attention_mask'].to(device)
    
    # Set model to evaluation mode
    model.eval()
    
    # Predict
    with torch.no_grad():
        outputs = model(input_ids, token_type_ids=None, attention_mask=attention_mask)
    
    logits = outputs.logits
    logits = logits.detach().cpu().numpy()
    
    # Get predicted class and confidence
    predicted_class_idx = np.argmax(logits, axis=1).flatten()[0]
    predicted_tag = label_encoder.inverse_transform([predicted_class_idx])[0]
    
    # Apply softmax to get probabilities
    probabilities = torch.softmax(outputs.logits, dim=1)
    confidence = probabilities[0][predicted_class_idx].item()
    
    return predicted_tag, confidence

# Function to get response
def get_response(tag):
    """Get a random response for the given tag"""
    for intent in intents_data['intents']:
        if intent['tag'] == tag:
            return random.choice(intent['responses'])
    return "I'm not sure how to respond to that."

# Custom CSS for styling
st.markdown("""
    <style>
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
        display: flex;
        max-width: 80%;
    }
    .chat-message.user {
        background-color: #0f4c75;
        margin-left: auto;
    }
    .chat-message.bot {
        background-color: #1b262c;
    }
    .stButton button {
        width: 100%;
        background-color: #3282b8;
        color: white;
    }
    .stTextInput>div>div>input {
        color: #ffffff;
    }
    </style>
    """, unsafe_allow_html=True)

# App title and description
st.title("🎓 College Inquiry Chatbot")
st.markdown("""
Welcome to our College Inquiry Chatbot! I can help you with information about:
- College timings and hours
- Courses offered
- Admission process
- Fee structure
- Hostel facilities
- And much more!

Ask me anything about our college!
""")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Sidebar with information and examples
with st.sidebar:
    st.header("About")
    st.markdown("""
    This chatbot is powered by BERT, a state-of-the-art natural language processing model.
    It has been fine-tuned to understand college-related queries and provide appropriate responses.
    """)
    
    st.header("Example Questions")
    example_questions = [
        "What is the college timing?",
        "What courses do you offer?",
        "What is the fee structure?",
        "Do you have hostel facilities?",
        "How can I contact the college?",
        "What is the admission process?"
    ]
    
    for question in example_questions:
        if st.button(question):
            # Add user message to chat history
            st.session_state.messages.append({"role": "user", "content": question})
            # Display user message in chat message container
            with st.chat_message("user"):
                st.markdown(question)
            
            # Get bot response
            intent, confidence = predict_intent(question)
            response = get_response(intent)
            
            # Display assistant response in chat message container
            with st.chat_message("assistant"):
                st.markdown(response)
                st.caption(f"Intent: {intent} (Confidence: {confidence:.2f})")
            
            # Add assistant response to chat history
            st.session_state.messages.append({"role": "assistant", "content": response})
    
    st.header("Model Information")
    st.write(f"Device: {device}")
    st.write(f"Number of classes: {len(label_encoder.classes_)}")
    
    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

# Chat input
if prompt := st.chat_input("Ask your question here..."):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    # Display user message in chat message container
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Get bot response
    intent, confidence = predict_intent(prompt)
    response = get_response(intent)
    
    # Display assistant response in chat message container
    with st.chat_message("assistant"):
        st.markdown(response)
        st.caption(f"Intent: {intent} (Confidence: {confidence:.2f})")
    
    # Add assistant response to chat history
    st.session_state.messages.append({"role": "assistant", "content": response})