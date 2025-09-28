import streamlit as st
import requests
import json
from datetime import datetime
from requests.exceptions import ConnectionError, RequestException

# Configuration
FASTAPI_URL = "http://localhost:8000"  # Adjust if FastAPI runs on a different host/port

# Initialize session state for chat history and feedback tracking
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "feedback_submitted" not in st.session_state:
    st.session_state.feedback_submitted = {}

# Streamlit UI Setup
st.title("Chat with Your Documents")

# Document Upload Section
st.header("Upload a Document")
uploaded_file = st.file_uploader("Choose a PDF or DOCX file", type=["pdf", "docx"])
if uploaded_file is not None:
    files = {"file": (uploaded_file.name, uploaded_file, uploaded_file.type)}
    try:
        response = requests.post(f"{FASTAPI_URL}/upload", files=files, timeout=10)
        if response.status_code == 200:
            st.success(response.json().get("message", "Document uploaded successfully"))
        else:
            st.error(f"Error uploading document: {response.json().get('detail', 'Unknown error')}")
    except ConnectionError as ce:
        st.error(f"Failed to connect to the backend server at {FASTAPI_URL}. Please ensure the FastAPI server is running. Error: {str(ce)}")
    except RequestException as re:
        st.error(f"Error communicating with the backend server: {str(re)}")
    except Exception as e:
        st.error(f"Unexpected error during upload: {str(e)}")

# Chat Interface
st.header("Chat Interface")
user_input = st.text_input("Enter your query", key="user_input")
if st.button("Send"):
    if user_input:
        # Add user message to chat history
        st.session_state.chat_history.append({
            "role": "user",
            "content": user_input,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        })

        # Send query to FastAPI backend
        try:
            response = requests.post(
                f"{FASTAPI_URL}/query",
                headers={"Content-Type": "application/json"},
                data=json.dumps({"query": user_input}),
                timeout=3000
            )
            if response.status_code == 200:
                result = response.json()
                # Debug: Display raw sources for verification
                st.write("**Debug - Raw Sources:**", result["sources"])
                # Add assistant response to chat history
                message_id = len(st.session_state.chat_history)
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": result["response"],
                    "sources": result["sources"],
                    "message_id": message_id,
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                })
            else:
                st.error(f"Error processing query: {response.json().get('detail', 'Unknown error')}")
        except ConnectionError as ce:
            st.error(f"Failed to connect to the backend server at {FASTAPI_URL}. Please ensure the FastAPI server is running. Error: {str(ce)}")
        except RequestException as re:
            st.error(f"Error communicating with the backend server: {str(re)}")
        except Exception as e:
            st.error(f"Unexpected error during query: {str(e)}")

# Display chat history
for message in st.session_state.chat_history:
    with st.container():
        if message["role"] == "user":
            # User message (right-aligned)
            st.markdown(
                f"""
                <div style='text-align: right; margin-bottom: 10px;'>
                    <div style='background-color: #DCF8C6; padding: 10px; border-radius: 10px; display: inline-block; color: #000000;'>
                        {message['content']}
                    </div>
                    <div style='color: #888; font-size: 12px; text-align: right;'>{message['timestamp']}</div>
                </div>
                """,
                unsafe_allow_html=True
            )
        else:
            # Assistant message (left-aligned)
            st.markdown(
                f"""
                <div style='text-align: left; margin-bottom: 10px;'>
                    <div style='background-color: #F0F0F0; padding: 10px; border-radius: 10px; display: inline-block; color: #333333;'>
                        {message['content']}
                    </div>
                    <div style='color: #888; font-size: 12px;'>{message['timestamp']}</div>
                </div>
                """,
                unsafe_allow_html=True
            )
            # Display sources
            with st.expander("Show Sources"):
                if not message["sources"]:
                    st.write("No sources available.")
                else:
                    for idx, source in enumerate(message["sources"], 1):
                        st.write(f"- **Source {idx}: Content:** {source['content'][:200]}...")
                        st.write(f"  **Metadata:** {source['metadata']}")

            # Feedback buttons
            if message["message_id"] not in st.session_state.feedback_submitted:
                col1, col2 = st.columns(2)
                with col1:
                    if st.button("👍 Thumbs Up", key=f"thumbs_up_{message['message_id']}"):
                        # Send feedback to FastAPI
                        try:
                            response = requests.post(
                                f"{FASTAPI_URL}/feedback",
                                headers={"Content-Type": "application/json"},
                                data=json.dumps({
                                    "query": st.session_state.chat_history[message["message_id"] - 1]["content"],
                                    "response": message["content"],
                                    "feedback": "positive"
                                }),
                                timeout=10
                            )
                            if response.status_code == 200:
                                st.success("Feedback submitted successfully!")
                                st.session_state.feedback_submitted[message["message_id"]] = "positive"
                            else:
                                st.error(f"Error submitting feedback: {response.json().get('detail', 'Unknown error')}")
                        except ConnectionError as ce:
                            st.error(f"Failed to connect to the backend server at {FASTAPI_URL}. Please ensure the FastAPI server is running. Error: {str(ce)}")
                        except RequestException as re:
                            st.error(f"Error communicating with the backend server: {str(re)}")
                        except Exception as e:
                            st.error(f"Unexpected error during feedback submission: {str(e)}")
                with col2:
                    if st.button("👎 Thumbs Down", key=f"thumbs_down_{message['message_id']}"):
                        # Send feedback to FastAPI
                        try:
                            response = requests.post(
                                f"{FASTAPI_URL}/feedback",
                                headers={"Content-Type": "application/json"},
                                data=json.dumps({
                                    "query": st.session_state.chat_history[message["message_id"] - 1]["content"],
                                    "response": message["content"],
                                    "feedback": "negative"
                                }),
                                timeout=10
                            )
                            if response.status_code == 200:
                                st.success("Feedback submitted successfully!")
                                st.session_state.feedback_submitted[message["message_id"]] = "negative"
                            else:
                                st.error(f"Error submitting feedback: {response.json().get('detail', 'Unknown error')}")
                        except ConnectionError as ce:
                            st.error(f"Failed to connect to the backend server at {FASTAPI_URL}. Please ensure the FastAPI server is running. Error: {str(ce)}")
                        except RequestException as re:
                            st.error(f"Error communicating with the backend server: {str(re)}")
                        except Exception as e:
                            st.error(f"Unexpected error during feedback submission: {str(e)}")
            else:
                st.write(f"Feedback already submitted: {st.session_state.feedback_submitted[message['message_id']]}")