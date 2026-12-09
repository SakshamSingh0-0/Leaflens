import streamlit as st
import warnings
from streamlit_option_menu import option_menu
from utils.preprocess import preprocess_image
from utils.predict import load_model, predict
from utils.chatbot import ask_groq

# Suppress PyTorch and Streamlit warnings
warnings.filterwarnings("ignore", category=UserWarning)

# -----------------------------------------------------------------------------
# 1. Page Configuration & Custom Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="LeafLens | Plant Health Suite",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Clean CSS Injection for Dashboard UI
st.markdown("""
    <style>
    /* Main Background */
    .stApp {
        background-color: #f8fafc;
    }
    
    /* Global Typography */
    h1, h2, h3, h4 {
        font-family: 'Inter', sans-serif;
        color: #0f172a;
    }

    /* Cards Layout Styling */
    .custom-card {
        background-color: #ffffff;
        padding: 24px;
        border-radius: 16px;
        box-shadow: 0 4px 18px rgba(0, 0, 0, 0.04);
        border: 1px solid #e2e8f0;
        margin-bottom: 20px;
    }

    /* Status Badge */
    .badge-success {
        background-color: #dcfce7;
        color: #15803d;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.85rem;
        display: inline-block;
        margin-bottom: 10px;
    }
    
    /* Hero Banner Styling */
    .hero-container {
        background: linear-gradient(135deg, #10b981 0%, #047857 100%);
        padding: 36px 40px;
        border-radius: 20px;
        color: white;
        margin-bottom: 28px;
        box-shadow: 0 10px 25px rgba(16, 185, 129, 0.25);
    }
    
    .hero-container h1 {
        color: #ffffff !important;
        font-weight: 800;
        font-size: 2.5rem;
        margin-bottom: 8px;
    }
    
    .hero-container p {
        font-size: 1.1rem;
        opacity: 0.95;
        margin: 0;
    }

    /* Hide Default Streamlit Chrome */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 2. Model Loader (Cached to avoid reload on interaction)
# -----------------------------------------------------------------------------
@st.cache_resource
def load_trained_model():
    try:
        model, class_names = load_model("models/best_plant_model.pth")
        return model, class_names
    except FileNotFoundError:
        return None, None
    except Exception:
        return None, None

model, class_names = load_trained_model()

# -----------------------------------------------------------------------------
# 3. Sidebar Navigation Panel
# -----------------------------------------------------------------------------
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/628/628324.png", width=65)
    st.markdown("## **LeafLens**")
    st.caption("AI-Powered Crop Pathology Assistant")
    st.markdown("---")

    selected_page = option_menu(
        menu_title=None,
        options=["Home", "Disease Detection", "AI Health Assistant", "About Project"],
        icons=["house-door", "search-heart", "chat-dots", "info-circle"],
        default_index=0,
        styles={
            "container": {"padding": "0!important", "background-color": "transparent"},
            "icon": {"font-size": "1.05rem"},
            "nav-link": {
                "font-size": "0.95rem",
                "text-align": "left",
                "margin": "4px 0px",
                "border-radius": "10px",
                "padding": "10px 14px",
            },
            "nav-link-selected": {
                "background-color": "#10b981",
                "font-weight": "600",
            },
        }
    )
    
    st.markdown("---")
    # Dynamic System Status Indicator
    if model is not None:
        st.success("🟢 Model Engine Ready")
    else:
        st.warning("🔴 Model Not Loaded")

# -----------------------------------------------------------------------------
# PAGE 1: HOME PAGE
# -----------------------------------------------------------------------------
if selected_page == "Home":
    st.markdown("""
        <div class="hero-container">
            <h1>Smart Plant Disease Detection</h1>
            <p>Upload crop leaf images for high-accuracy vision AI detection, instant treatment guidelines, and expert assistant consultation.</p>
        </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
            <div class="custom-card">
                <h3>🔍 Neural Vision</h3>
                <p style="color: #64748b;">EfficientNet-B2 deep neural network fine-tuned for precise leaf pathogen identification.</p>
            </div>
        """, unsafe_allow_html=True)
        
    with col2:
        st.markdown("""
            <div class="custom-card">
                <h3>🤖 LLM Agronomist</h3>
                <p style="color: #64748b;">Context-aware AI chatbot delivering tailored organic and chemical treatment advice.</p>
            </div>
        """, unsafe_allow_html=True)
        
    with col3:
        st.markdown("""
            <div class="custom-card">
                <h3>🌿 Crop Wellness</h3>
                <p style="color: #64748b;">Proactive preventative guidelines to boost crop yield and minimize farm losses.</p>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("### 📌 How to use")
    col_a, col_b = st.columns(2)
    with col_a:
        st.info("**1. Image Scan:** Go to the **Disease Detection** tab and upload a clear picture of the leaf.")
    with col_b:
        st.info("**2. AI Consultation:** Open the **AI Health Assistant** to ask follow-up questions about treatments.")

# -----------------------------------------------------------------------------
# PAGE 2: DISEASE DETECTION
# -----------------------------------------------------------------------------
elif selected_page == "Disease Detection":
    st.title("🔍 Leaf Sample Analysis")
    st.write("Upload a clear leaf photo below to run disease diagnostics.")
    st.markdown("---")

    col_upload, col_result = st.columns([1, 1], gap="large")

    with col_upload:
        st.markdown("#### 📤 Upload Photo")
        uploaded_file = st.file_uploader("Choose a leaf image (JPG, PNG)", type=["jpg", "jpeg", "png"])
        
        if uploaded_file:
            st.image(uploaded_file, caption="Uploaded Sample", use_container_width=True)

    with col_result:
        st.markdown("#### 📊 Diagnostic Results")
        
        if uploaded_file:
            if model is None or class_names is None:
                st.error("⚠️ Model file not found! Please place `best_plant_model.pth` in the `models/` folder.")
            else:
                with st.spinner("Analyzing image features..."):
                    image_tensor = preprocess_image(uploaded_file)
                    predicted_class, confidence = predict(model, image_tensor, class_names)
                    
                st.session_state.predicted_disease = predicted_class
                
                # Result Card
                st.markdown(f"""
                    <div class="custom-card" style="border-left: 6px solid #10b981;">
                        <span class="badge-success">Classification Complete</span>
                        <h2 style="margin-top: 5px; margin-bottom: 5px;">{predicted_class}</h2>
                        <p style="color: #64748b; font-size: 1.05rem; margin: 0;">Inference Confidence: <b>{confidence:.2f}%</b></p>
                    </div>
                """, unsafe_allow_html=True)

                # Fetch AI Overview ONCE per unique prediction
                if "disease_info" not in st.session_state or st.session_state.get("last_predicted") != predicted_class:
                    with st.spinner("Retrieving expert recommendations..."):
                        prompt_text = f"The detected plant disease is '{predicted_class}'. Briefly outline: 1. Key Symptoms 2. Causes 3. Organic & Chemical Remedies."
                        payload = [
                            {"role": "system", "content": "You are a professional agricultural expert. Respond in concise, easy-to-read markdown bullet points."},
                            {"role": "user", "content": prompt_text}
                        ]
                        st.session_state.disease_info = ask_groq(payload)
                        st.session_state.last_predicted = predicted_class

                with st.expander("💡 View Symptoms & Treatment Protocol", expanded=True):
                    st.write(st.session_state.disease_info)
        else:
            st.info("👈 Please upload an image on the left panel to display detection results.")

# -----------------------------------------------------------------------------
# PAGE 3: AI HEALTH ASSISTANT
# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
# PAGE 3: AI HEALTH ASSISTANT
# -----------------------------------------------------------------------------
elif selected_page == "AI Health Assistant":
    st.title("🤖 Plant Health Chatbot")
    
    current_disease = st.session_state.get("predicted_disease")
    if current_disease:
        st.success(f"🌿 **Active Diagnosis Context:** {current_disease}")
    else:
        st.info("💡 **Tip:** Analyze a leaf image under 'Disease Detection' to provide disease context.")

    st.markdown("---")

    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display past chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat Input Box
    if user_input := st.chat_input("Ask a question about remedies, fertilizers, or plant care..."):
        # 1. Display user message immediately
        with st.chat_message("user"):
            st.markdown(user_input)

        disease_context = st.session_state.get("predicted_disease", "No active context")

        # 2. Build conversation payload
        full_conversation = [
            {
                "role": "system",
                "content": f"You are an expert plant pathologist. Active plant context: {disease_context}. Provide helpful, concise, and direct answers."
            }
        ]

        # Add history
        for msg in st.session_state.messages:
            full_conversation.append({
                "role": msg["role"],
                "content": msg["content"]
            })

        # Add current user prompt
        full_conversation.append({
            "role": "user",
            "content": user_input
        })

        # 3. Get response from Groq
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = ask_groq(full_conversation)
                st.markdown(response)

        # 4. Save both messages to history
        st.session_state.messages.append({"role": "user", "content": user_input})
        st.session_state.messages.append({"role": "assistant", "content": response})
        
        # Rerun to keep state updated cleanly
        st.rerun()

# -----------------------------------------------------------------------------
# PAGE 4: ABOUT PROJECT
# -----------------------------------------------------------------------------
elif selected_page == "About Project":
    st.title("ℹ️ Project Architecture")
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="custom-card">
            <h3>⚙️ Technical Details</h3>
            <ul>
                <li><b>Computer Vision Model:</b> EfficientNet-B2 fine-tuned with Custom Self-Attention Layers</li>
                <li><b>Generative AI API:</b> Groq API running <code>llama-3.1-8b-instant</code></li>
                <li><b>Frontend Engine:</b> Streamlit Framework with custom UI components</li>
                <li><b>Preprocessing:</b> PyTorch Torchvision Image Transformations</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
    with col2:
        st.markdown("""
        <div class="custom-card">
            <h3>🎯 Key System Capabilities</h3>
            <ul>
                <li><b>Fast Inference:</b> Highly efficient model architecture suitable for CPU/GPU deployment</li>
                <li><b>Context-Aware Chat:</b> Seamless memory passing between vision output and LLM conversation</li>
                <li><b>Robust UI:</b> Clean layout designed for desktop and mobile browsers</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)