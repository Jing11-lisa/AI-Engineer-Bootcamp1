import os
import json
import logging
import traceback
from logging.handlers import RotatingFileHandler
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from langchain_community.embeddings.openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint,HuggingFacePipeline
from langchain_community.vectorstores import FAISS
from langchain.chat_models.openai import ChatOpenAI
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document, SystemMessage, HumanMessage
from langchain_community.utilities import GoogleSerperAPIWrapper
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from pypdf import PdfReader
import docx2txt
import io
import yaml
from typing import List, Dict, Any
from typing import Optional

# Load environment variables
load_dotenv()

# Configure logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)  # Set to DEBUG for detailed logging

# Create a rotating file handler (max 5MB, keep 3 backups)
file_handler = RotatingFileHandler("app.log", maxBytes=5*1024*1024, backupCount=3)
file_handler.setLevel(logging.DEBUG)

# Create a console handler for real-time logging
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.DEBUG)

# Define a detailed log format
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - [%(threadName)s] - %(message)s')
file_handler.setFormatter(formatter)
console_handler.setFormatter(formatter)

# Add handlers to the logger
logger.addHandler(file_handler)
logger.addHandler(console_handler)

# Load configuration from config.yaml
logger.debug("Loading configuration from config.yaml")
try:
    with open("config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    logger.debug(f"Configuration loaded: {config}")
except Exception as e:
    logger.error(f"Failed to load configuration: {str(e)}", exc_info=True)
    raise

# Initialize FastAPI app
app = FastAPI()

# Pydantic models for request bodies
class QueryRequest(BaseModel):
    query: str

class FeedbackRequest(BaseModel):
    query: str
    response: str
    feedback: str  # "positive" or "negative"

class ModelParameters(BaseModel):
    local_model_task_type: Optional[str] = None
    local_max_tokens: Optional[int] = None
    local_top_k: Optional[int] = None
    local_top_p: Optional[float] = None
    local_repetition_penalty: Optional[float] = None
    temperature: Optional[float] = None

class DocumentProcessor:
    """Class to handle document processing and ingestion."""
    
    def __init__(self):
        logger.debug("Initializing DocumentProcessor")
        self.embeddings = self.get_embedding_model(config["model_params"]["deployment_mode_embedding"])
        self.chat_model = self.get_language_model(config["model_params"]["deployment_mode_llm"])
        self.paths = config["paths"]
        self.faiss_config = config["faiss"]
        self.text_splitter_config = config["text_splitter"]
        logger.debug(f"Paths: {self.paths}, FAISS Config: {self.faiss_config}, Text Splitter Config: {self.text_splitter_config}")
        
        # Initialize document and feedback vector stores using a helper method
        self.document_vectorstore = self._initialize_vectorstore(
            self.paths["document_faiss_path"],
            "document FAISS index"
        )
        self.feedback_vectorstore = self._initialize_vectorstore(
            self.paths["feedback_faiss_path"],
            "feedback FAISS index"
        )

        # Load prompt template
        logger.debug(f"Loading prompt template from {self.paths['prompt_file']}")
        try:
            with open(self.paths["prompt_file"], "r", encoding="utf-8") as f:
                self.prompt_template = yaml.safe_load(f)["prompt_template"]
            logger.debug(f"Prompt template loaded: {self.prompt_template[:100]}...")
        except Exception as e:
            logger.error(f"Error loading prompt template: {str(e)}", exc_info=True)
            raise
        
    def get_language_model(self, deployment_mode):
        if deployment_mode == 'online':
            logger.debug(f"Using {deployment_mode} deployment mode")
            chat_model = ChatOpenAI(temperature=config["model_params"]["temperature"],
                                     openai_api_base=config['model_params']['openai_api_base'],
                                     model_name=config['model_params']['online_model_name'],
                                     openai_api_key=os.environ['CLOUDSWAY_API_KEY'])
            
        elif deployment_mode == 'huggingface':
            logger.debug(f"Using {deployment_mode} deployment mode")
            model_id =config["model_params"]["hf_model_repo_id"]
            logger.debug(f"Using {model_id}")
            llm = HuggingFaceEndpoint(
                task = config["model_params"]["local_model_task_type"],
                repo_id = model_id,
                max_new_tokens=config["model_params"]["local_max_tokens"],
                top_k=config["model_params"]["local_top_k"],
                top_p=config["model_params"]["local_top_p"],
                temperature=config["model_params"]["temperature"],
                repetition_penalty=config["model_params"]["local_repetition_penalty"],
                huggingfacehub_api_token=os.environ["huggingfacehub_api_token"],
                do_sample=True
            )
            
            chat_model = ChatHuggingFace(llm=llm, verbose=True)
            
        elif deployment_mode == 'local':
            model_id =config["model_params"]["local_model_id"]
            logger.debug(f"Using {deployment_mode} deployment mode")
            logger.debug(f"Loading {model_id}")
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            model = AutoModelForCausalLM.from_pretrained(model_id)
            pipe = pipeline(config["model_params"]["local_model_task_type"],
                                model=model,
                                tokenizer=tokenizer,
                                max_new_tokens=config["model_params"]["local_max_tokens"],
                                top_k=config["model_params"]["local_top_k"],
                                top_p=config["model_params"]["local_top_p"],
                                temperature=config["model_params"]["temperature"],
                                repetition_penalty=config["model_params"]["local_repetition_penalty"],
                                do_sample=True)
            chat_model = HuggingFacePipeline(pipeline=pipe)
        return chat_model
        
    
    def get_embedding_model(self, deployment_mode):
        if deployment_mode == 'online':
            embedding_model = OpenAIEmbeddings()
            
        elif deployment_mode == 'local':
            model_name =config["model_params"]["local_embedding_model"]
            logger.debug(f"Loading {model_name}")
            embedding_model = HuggingFaceEmbeddings(model_name=model_name)
        return embedding_model


    def _initialize_vectorstore(self, path: str, index_name: str) -> FAISS:
        """Initialize a FAISS vector store, either by loading or creating a new one."""
        logger.debug(f"Initializing {index_name} at path: {path}")
        try:
            if os.path.exists(path):
                logger.info(f"Loading existing {index_name} from {path}")
                vectorstore = FAISS.load_local(
                    path, self.embeddings, allow_dangerous_deserialization=True
                )
                logger.debug(f"Loaded {index_name} successfully")
            else:
                logger.info(f"Creating new {index_name} at {path}")
                vectorstore = FAISS.from_texts([""], self.embeddings)
                vectorstore.save_local(path)
                logger.debug(f"Created and saved new {index_name}")
            return vectorstore
        except Exception as e:
            logger.error(f"Error initializing {index_name}: {str(e)}", exc_info=True)
            raise HTTPException(status_code=500, detail=f"Error initializing {index_name}: {str(e)}")
        
    def preprocess_text(self,text: str) -> str:
        """Preprocess text by removing newlines and extra spaces."""
        logger.debug("Preprocessing text")
        return text.replace("\n", " ").replace("  ", " ")

    def process_document(self, file: UploadFile) -> List[Document]:
        """Process uploaded document and return split chunks."""
        logger.debug(f"Processing document: {file.filename}, Content-Type: {file.content_type}")
        try:
            documents = []
            if file.content_type == "application/pdf":
                logger.debug("Processing PDF document")
                reader = PdfReader(io.BytesIO(file.file.read()))
                for page_num, page in enumerate(reader.pages):
                    text = page.extract_text()
                    text = self.preprocess_text(text)
                    if text:
                        documents.append(Document(page_content=text, metadata={"source": file.filename, "page": page_num}))
                        logger.debug(f"Extracted text from page {page_num}: {text[:50]}...")
            elif file.content_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
                logger.debug("Processing DOCX document")
                text = docx2txt.process(io.BytesIO(file.file.read()))
                text = self.preprocess_text(text)
                if text:
                    documents = [Document(page_content=text, metadata={"source": file.filename})]
                    logger.debug(f"Extracted text: {text[:50]}...")
            else:
                logger.warning(f"Unsupported file type: {file.content_type}")
                raise ValueError("Unsupported file type")

            # Split into chunks
            logger.debug("Splitting document into chunks")
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.text_splitter_config["chunk_size"],
                chunk_overlap=self.text_splitter_config["chunk_overlap"]
            )
            chunks = text_splitter.split_documents(documents)
            logger.debug(f"Document split into {len(chunks)} chunks")
            return chunks
        except Exception as e:
            logger.error(f"Error processing document {file.filename}: {str(e)}", exc_info=True)
            raise

class DocumentManager:
    """Class to manage document ingestion and retrieval."""
    
    def __init__(self, processor: DocumentProcessor):
        logger.debug("Initializing DocumentManager")
        self.processor = processor
        self.paths = config["paths"]
        self.faiss_config = config["faiss"]

    def load_ingested_docs(self) -> List[str]:
        """Load the list of ingested documents from JSON file."""
        logger.debug(f"Loading ingested documents from {self.paths['ingested_docs_file']}")
        try:
            if os.path.exists(self.paths["ingested_docs_file"]):
                with open(self.paths["ingested_docs_file"], "r", encoding="utf-8") as f:
                    ingested_docs = json.load(f)
                logger.debug(f"Loaded ingested documents: {ingested_docs}")
                return ingested_docs
            logger.info("No ingested_documents.json found; starting with an empty list.")
            return []
        except Exception as e:
            logger.error(f"Error loading ingested documents: {str(e)}", exc_info=True)
            raise

    def save_ingested_docs(self, ingested_docs: List[str]) -> None:
        """Save the updated list of ingested documents to JSON file."""
        logger.debug(f"Saving ingested documents to {self.paths['ingested_docs_file']}: {ingested_docs}")
        try:
            with open(self.paths["ingested_docs_file"], "w", encoding="utf-8") as f:
                json.dump(ingested_docs, f, ensure_ascii=False, indent=4)
            logger.debug("Ingested documents saved successfully")
        except Exception as e:
            logger.error(f"Error saving ingested documents: {str(e)}", exc_info=True)
            raise

    def upload_document(self, file: UploadFile) -> Dict[str, str]:
        """Upload and ingest a document into the FAISS vector store."""
        logger.info(f"Received upload request for document: {file.filename}")
        try:
            ingested_docs = self.load_ingested_docs()

            if file.filename in ingested_docs:
                logger.info(f"Document '{file.filename}' has already been ingested.")
                response = {"message": f"Document '{file.filename}' has already been ingested."}
                logger.debug(f"Upload response: {response}")
                return response

            chunks = self.processor.process_document(file)
            logger.debug(f"Adding {len(chunks)} chunks to document vector store")
            self.processor.document_vectorstore.add_documents(chunks)
            logger.debug(f"Saving document vector store to {self.processor.paths['document_faiss_path']}")
            self.processor.document_vectorstore.save_local(self.processor.paths["document_faiss_path"])

            ingested_docs.append(file.filename)
            self.save_ingested_docs(ingested_docs)

            logger.info(f"Successfully ingested document: {file.filename}")
            response = {"message": f"Document '{file.filename}' uploaded and indexed successfully."}
            logger.debug(f"Upload response: {response}")
            return response
        except ValueError as ve:
            logger.error(f"Invalid file type for {file.filename}: {str(ve)}", exc_info=True)
            raise HTTPException(status_code=400, detail=f"Invalid file type: {str(ve)}")
        except Exception as e:
            logger.error(f"Failed to process document {file.filename}: {str(e)}", exc_info=True)
            raise HTTPException(status_code=500, detail=f"Error processing document: {str(e)}")

class QueryHandler:
    """Class to handle query submission and response generation."""
    
    def __init__(self, processor: DocumentProcessor):
        logger.debug("Initializing QueryHandler")
        self.processor = processor
        self.faiss_config = config["faiss"]

    def retrieve_documents(self, query: str) -> List[Document]:
        """Retrieve relevant documents from the FAISS vector store."""
        logger.debug(f"Retrieving documents for query: {query}")
        try:
            retrieved_docs = self.processor.document_vectorstore.similarity_search(
                query, k=self.faiss_config["similarity_search_k_docs"]
            )
            # Filter out empty or irrelevant documents
            retrieved_docs = [doc for doc in retrieved_docs if doc.page_content and doc.page_content.strip()]
            logger.info(f"Retrieved {len(retrieved_docs)} documents for query: {query}. Content: {[doc.page_content[:50] for doc in retrieved_docs]}")
            return retrieved_docs
        except Exception as e:
            logger.error(f"Error retrieving documents for query '{query}': {str(e)}", exc_info=True)
            raise

    def perform_web_search(self, query: str) -> str:
        """Perform a web search using GoogleSerperAPIWrapper."""
        logger.debug(f"Performing web search for query: {query}")
        try:
            search = GoogleSerperAPIWrapper()
            web_search_results = search.run(query)
            logger.info(f"Web search triggered. Results: {web_search_results}")
            return web_search_results
        except Exception as e:
            logger.error(f"Error performing web search for query '{query}': {str(e)}", exc_info=True)
            return ""

    def retrieve_feedback(self, query: str) -> tuple[List[str], List[str], List[Document]]:
        """Retrieve positive and negative feedback examples from FAISS, along with raw feedback documents."""
        logger.debug(f"Retrieving feedback for query: {query}")
        try:
            feedback_docs = self.processor.feedback_vectorstore.similarity_search(
                query, k=self.faiss_config["similarity_search_k_feedback"]
            )
            positive_examples = [
                f"Query: {doc.page_content}\nResponse: {doc.metadata['generation']}"
                for doc in feedback_docs if doc.metadata.get("feedback") == "positive"
            ]
            negative_examples = [
                f"Query: {doc.page_content}\nResponse: {doc.metadata['generation']}"
                for doc in feedback_docs if doc.metadata.get("feedback") == "negative"
            ]
            logger.info(f"Retrieved {len(feedback_docs)} feedback documents. Positive examples: {positive_examples}, Negative examples: {negative_examples}")
            return positive_examples, negative_examples, feedback_docs
        except Exception as e:
            logger.error(f"Error retrieving feedback for query '{query}': {str(e)}", exc_info=True)
            return [], [], []

    def submit_query(self, query: str) -> Dict[str, Any]:
        """Handle query submission and response generation."""
        logger.info(f"Received query request: {query}")
        try:
            # Retrieve relevant documents
            retrieved_docs = self.retrieve_documents(query)

            # Perform web search (always, for better results)
            web_search_results = self.perform_web_search(query)

            # Retrieve feedback examples and raw feedback documents
            positive_examples, negative_examples, feedback_docs = self.retrieve_feedback(query)

            # Substitute placeholders in the prompt template
            documents_text = "\n\n".join([doc.page_content for doc in retrieved_docs])
            logger.debug(f"Documents text: {documents_text[:200]}...")
            formatted_prompt = self.processor.prompt_template.format(
                positive_examples="\n".join(positive_examples) if positive_examples else "None available.",
                negative_examples="\n".join(negative_examples) if negative_examples else "None available.",
                documents_text=documents_text if documents_text else "No documents retrieved.",
                web_search_results=web_search_results if web_search_results else "No additional info."
            )
            logger.debug(f"Formatted prompt: {formatted_prompt[:200]}...")

            # Construct system and human messages
            system_message = SystemMessage(content=formatted_prompt)
            human_message = HumanMessage(content=query)
            logger.debug(f"System message: {system_message.content[:200]}...")
            logger.debug(f"Human message: {human_message.content}")

            # Generate response using the LLM
            logger.debug("Generating response using LLM")
            if config["model_params"]["deployment_mode_llm"] == 'local':
                response = self.processor.chat_model.invoke(f"{formatted_prompt}/n/nUser Query:{query}")
            else:
                response = self.processor.chat_model.invoke([system_message, human_message]).content
            logger.info(f"Response generated: {response}...")

            # Prepare the sources list with content and metadata
            sources = [
                {"content": doc.page_content, "metadata": doc.metadata}
                for doc in retrieved_docs
            ]
            # Add feedback documents to sources
            if feedback_docs:
                feedback_entry = {
                    "content": f"Feedback: {feedback_docs}",
                    "metadata": {"source": "feedback"}
                }
                sources.append(feedback_entry)
                logger.debug(f"Added feedback to sources: {feedback_entry}")
            # Add web search results to sources
            if web_search_results:
                web_search_entry = {
                    "content": f"Web Search: {web_search_results}",
                    "metadata": {"source": "web"}
                }
                sources.append(web_search_entry)
                logger.debug(f"Added web search to sources: {web_search_entry}")
            logger.info(f"Final sources list: {sources}")

            response_data = {
                "response": response,
                "sources": sources
            }
            logger.info(f"Returning response: {response_data}")
            return response_data
        except Exception as e:
            logger.error(f"Error processing query '{query}': {str(e)}", exc_info=True)
            raise HTTPException(status_code=500, detail=f"Error generating response: {str(e)}")

class FeedbackManager:
    """Class to manage feedback storage and retrieval."""
    
    def __init__(self, processor: DocumentProcessor):
        logger.debug("Initializing FeedbackManager")
        self.processor = processor
        self.paths = config["paths"]

    def save_feedback_to_json(self, feedback_entry: Dict[str, str]) -> None:
        """Save feedback to a JSON file."""
        logger.debug(f"Saving feedback to JSON: {feedback_entry}")
        try:
            if os.path.exists(self.paths["feedback_file"]):
                with open(self.paths["feedback_file"], "r", encoding="utf-8") as f:
                    feedback_data = json.load(f)
                logger.debug(f"Loaded existing feedback data: {len(feedback_data)} entries")
            else:
                feedback_data = []
                logger.info("No feedback.json found; starting with an empty list")

            feedback_data.append(feedback_entry)
            with open(self.paths["feedback_file"], "w", encoding="utf-8") as f:
                json.dump(feedback_data, f, ensure_ascii=False, indent=4)
            logger.info(f"Saved feedback to JSON file: {self.paths['feedback_file']}")
        except Exception as e:
            logger.error(f"Error saving feedback to JSON: {str(e)}", exc_info=True)
            raise
    
    def read_feedback_from_json(self) -> List[Dict[str, str]]:
        """Read feedback from a JSON file."""
        logger.debug("Reading feedback from JSON")
        try:
            if os.path.exists(self.paths["feedback_file"]):
                with open(self.paths["feedback_file"], "r", encoding="utf-8") as f:
                    feedback_data = json.load(f)
                logger.debug(f"Loaded feedback data: {feedback_data}")
                return feedback_data
            logger.info("No feedback.json found; returning an empty list")
            return []
        except Exception as e:
            logger.error(f"Error reading feedback from JSON: {str(e)}", exc_info=True)
            raise

    def submit_feedback(self, request: FeedbackRequest) -> Dict[str, str]:
        """Store feedback in FAISS and JSON."""
        logger.info(f"Received feedback request: {request.dict()}")
        try:
            # Create a Document object for FAISS ingestion
            feedback_doc = Document(
                page_content=request.query,
                metadata={"generation": request.response, "feedback": request.feedback}
            )
            logger.debug(f"Created feedback document: {feedback_doc}")
            
            # Add feedback to the FAISS vector store and save it
            logger.debug("Adding feedback to FAISS vector store")
            self.processor.feedback_vectorstore.add_documents([feedback_doc])
            logger.debug(f"Saving feedback vector store to {self.processor.paths['feedback_faiss_path']}")
            self.processor.feedback_vectorstore.save_local(self.processor.paths["feedback_faiss_path"])
            logger.info(f"Stored {request.feedback} feedback for query: {request.query} to FAISS")

            # Prepare the feedback entry for JSON
            feedback_entry = {
                "query": request.query,
                "response": request.response,
                "feedback": request.feedback
            }
            
            # Save to JSON
            self.save_feedback_to_json(feedback_entry)

            response = {"message": "Feedback received and stored successfully."}
            logger.info(f"Feedback response: {response}")
            return response
        except Exception as e:
            logger.error(f"Error storing feedback: {str(e)}", exc_info=True)
            raise HTTPException(status_code=500, detail=f"Error storing feedback: {str(e)}")

def update_model_parameters(params: ModelParameters):
    logger.info(f"Received request to update model parameters: {params}")
    try:
        # Load current config
        with open("config.yaml", "r", encoding="utf-8") as f:
            current_config = yaml.safe_load(f)
        
        # Update model parameters
        update_dict = {}
        if params.local_model_task_type is not None:
            update_dict["local_model_task_type"] = params.local_model_task_type
        if params.local_max_tokens is not None:
            update_dict["local_max_tokens"] = params.local_max_tokens
        if params.local_top_k is not None:
            update_dict["local_top_k"] = params.local_top_k
        if params.local_top_p is not None:
            update_dict["local_top_p"] = params.local_top_p
        if params.local_repetition_penalty is not None:
            update_dict["local_repetition_penalty"] = params.local_repetition_penalty
        if params.temperature is not None:
            update_dict["temperature"] = params.temperature
        
        current_config["model_params"].update(update_dict)
        
        # Save updated config
        with open("config.yaml", "w", encoding="utf-8") as f:
            yaml.dump(current_config, f, default_flow_style=False)
        
        logger.info("Model parameters updated successfully")
        return {"message": "Model parameters updated successfully", "updated_params": update_dict}
    except Exception as e:
        logger.error(f"Error updating model parameters: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error updating model parameters: {str(e)}")

# Initialize classes
logger.debug("Initializing processor and managers")
processor = DocumentProcessor()
document_manager = DocumentManager(processor)
query_handler = QueryHandler(processor)
feedback_manager = FeedbackManager(processor)

# API Endpoints
@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    return document_manager.upload_document(file)

@app.post("/query")
async def submit_query(request: QueryRequest):
    return query_handler.submit_query(request.query)

@app.post("/feedback")
async def submit_feedback(request: FeedbackRequest):
    return feedback_manager.submit_feedback(request)

@app.get("/get_feedback_json")
async def get_feedback_json():
    return feedback_manager.read_feedback_from_json()

@app.get("/get_ingested_dcouments")
async def get_ingested_dcouments():
    return DocumentManager(processor).load_ingested_docs()

@app.patch("/update_model_parameters")
async def change_model_parameters(params: ModelParameters):
    return update_model_parameters(params)

@app.get("/")
async def root():
    logger.debug("Received GET request to /")
    return {"message": "FastAPI server is running"}