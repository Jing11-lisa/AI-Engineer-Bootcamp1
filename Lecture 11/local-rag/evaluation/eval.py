import logging
import os
import json
import re
import uuid
import warnings
from typing import Dict, List, Tuple, Optional, Any
import argparse
from pydantic import BaseModel, Field

import pandas as pd
import numpy as np
import yaml
import requests
from tqdm import tqdm
from dotenv import load_dotenv

from langchain.document_loaders import PyPDFLoader
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document

from ragas import evaluate, EvaluationDataset
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    LLMContextRecall,
    Faithfulness,
    FactualCorrectness,
    ResponseRelevancy,
    LLMContextPrecisionWithoutReference,
    NonLLMContextPrecisionWithReference
)

# Load environment variables
load_dotenv('../.env')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("rag_evaluation.log"),
        # logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class Config(BaseModel):
    """Configuration for the RAG evaluation pipeline."""
    
    # Document processing
    pdf_path: str = Field(..., description="Path to the PDF document")
    chunk_size: int = Field(1000, description="Size of document chunks")
    chunk_overlap: int = Field(200, description="Overlap between document chunks")
    
    # LLM configuration
    llm_model: str = Field("gpt-4o", description="LLM model to use")
    embedding_model: str = Field("openai_embedding", description="Embedding model to use")
    
    # API configuration
    api_url: str = Field("http://localhost:8000", description="URL for the RAG API")
    api_timeout: int = Field(3000, description="Timeout for API requests in seconds")
    
    # Evaluation configuration
    questions_per_chunk: int = Field(1, description="Number of questions to generate per chunk")
    output_dir: str = Field("./results", description="Directory to save results")
    
    @classmethod
    def from_yaml(cls, yaml_path: str) -> "Config":
        """Load configuration from a YAML file."""
        with open(yaml_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        return cls(**config_dict)

class QuestionContextEvalDataset(BaseModel):
    """Dataset for question-context evaluation."""
    
    queries: Dict[str, str] = Field(..., description="Dict id -> query")
    corpus: Dict[str, str] = Field(..., description="Dict id -> string")
    relevant_docs: Dict[str, List[str]] = Field(..., description="Query id -> list of doc ids")
    mode: str = Field("text", description="Mode of the dataset")

    @property
    def query_docid_pairs(self) -> List[Tuple[str, List[str]]]:
        """Get query, relevant doc ids."""
        return [
            (query, self.relevant_docs[query_id])
            for query_id, query in self.queries.items()
        ]

    def save_json(self, path: str) -> None:
        """Save dataset to JSON."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.dict(), f, indent=4)

    @classmethod
    def from_json(cls, path: str) -> "QuestionContextEvalDataset":
        """Load dataset from JSON."""
        with open(path, 'r') as f:
            data = json.load(f)
        return cls(**data)

class RAGEvaluationPipeline:
    """Pipeline for evaluating RAG systems."""
    
    DEFAULT_QA_GENERATE_PROMPT_TMPL = """\
Context information is below.

---------------------
{context_str}
---------------------

Given the context information and no prior knowledge.
generate questions based on the below query.

You are a Teacher/ Professor. Your task is to setup \
{num_questions_per_chunk} questions for an upcoming \
quiz/examination. The questions should be diverse in nature \
across the document. Restrict the questions to the \
context information provided."
"""

    QA_ANSWER_PROMPT_TMPL = """\
Context information is below.

---------------------
{context_str}
---------------------

Given the context information and no prior knowledge.
generate answer based on the below query.

{query}
"""

    def __init__(self, config: Config):
        """Initialize the pipeline with configuration."""
        self.config = config
        self._setup_directories()
        self._initialize_components()
        
    def _setup_directories(self):
        """Create necessary directories."""
        os.makedirs(self.config.output_dir, exist_ok=True)
        
    def _initialize_components(self):
        """Initialize LLM and embedding components."""
        try:
            self.llm = ChatOpenAI(model=self.config.llm_model)
            self.embeddings = OpenAIEmbeddings()
            self.evaluator_llm = LangchainLLMWrapper(self.llm)
            logger.info(f"Initialized LLM model: {self.config.llm_model}")
        except Exception as e:
            logger.error(f"Failed to initialize LLM components: {str(e)}")
            raise
            
    def load_document(self) -> str:
        """Load document from PDF."""
        try:
            logger.info(f"Loading document from {self.config.pdf_path}")
            loader = PyPDFLoader(self.config.pdf_path)
            documents = loader.load()
            logger.info(f"Loaded {len(documents)} pages from document")
            return documents[0].page_content
        except Exception as e:
            logger.error(f"Failed to load document: {str(e)}")
            raise
            
    def split_text(self, text: str) -> List[Document]:
        """Split text into chunks."""
        try:
            logger.info(f"Splitting text into chunks (size={self.config.chunk_size}, overlap={self.config.chunk_overlap})")
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.config.chunk_size,
                chunk_overlap=self.config.chunk_overlap
            )
            docs = text_splitter.create_documents([text])
            
            for i, doc in enumerate(docs):
                doc.metadata = {"doc_id": f"doc_{i}"}
                
            logger.info(f"Created {len(docs)} document chunks")
            return docs
        except Exception as e:
            logger.error(f"Failed to split text: {str(e)}")
            raise
    
    def generate_question_context_pairs(
        self,
        documents: List[Document],
        prompt_template: Optional[str] = None,
    ) -> QuestionContextEvalDataset:
        """Generate question-context pairs from documents."""
        if prompt_template is None:
            prompt_template = self.DEFAULT_QA_GENERATE_PROMPT_TMPL
            
        doc_dict = {doc.metadata["doc_id"]: doc.page_content for doc in documents}
        queries = {}
        relevant_docs = {}
        
        logger.info(f"Generating {self.config.questions_per_chunk} questions per chunk")
        for doc_id, text in tqdm(doc_dict.items(), desc="Generating questions"):
            try:
                query = prompt_template.format(
                    context_str=text, 
                    num_questions_per_chunk=self.config.questions_per_chunk
                )
                response = self.llm.invoke(query).content
                result = re.split(r"\n+", response.strip())
                
                questions = [
                    re.sub(r"^\d+[\).\s]", "", question).strip() for question in result
                ]
                questions = [question for question in questions if len(question) > 0][
                    :self.config.questions_per_chunk
                ]
                
                num_questions_generated = len(questions)
                if num_questions_generated < self.config.questions_per_chunk:
                    warnings.warn(
                        f"Fewer questions generated ({num_questions_generated}) "
                        f"than requested ({self.config.questions_per_chunk})."
                    )
                    
                for question in questions:
                    question_id = str(uuid.uuid4())
                    queries[question_id] = question
                    relevant_docs[question_id] = [doc_id]
            except Exception as e:
                logger.error(f"Error generating questions for document {doc_id}: {str(e)}")
        
        logger.info(f"Generated {len(queries)} questions total")
        return QuestionContextEvalDataset(
            queries=queries, corpus=doc_dict, relevant_docs=relevant_docs
        )
    
    def convert_query_to_corpus_mapping(self, data_string: str) -> Dict[str, str]:
        """Convert query dataset to corpus mapping."""
        try:
            data = json.loads(data_string)
            
            queries = data['queries']
            corpus = data['corpus']
            relevant_docs = data['relevant_docs']
            
            result = {}
            
            logger.info("Converting queries to corpus mapping")
            for query_id, query_text in tqdm(queries.items(), total=len(queries), desc="Processing Queries"):
                doc_ids = relevant_docs.get(query_id, [])
                
                corpus_content = ""
                for doc_id in doc_ids:
                    if doc_id in corpus:
                        if corpus_content:
                            corpus_content += "\n\n"
                        corpus_content += corpus[doc_id]
                
                truncated_query = query_text.split(':')[-1]
                key = f"query_{list(queries.keys()).index(query_id) + 1}: {truncated_query}"
                
                result[key] = corpus_content
            
            logger.info(f"Created mapping for {len(result)} queries")
            return result
        except Exception as e:
            logger.error(f"Failed to convert query to corpus mapping: {str(e)}")
            raise
    
    def ask_llm(self, query: str) -> Dict[str, Any]:
        """Query the RAG system."""
        try:
            logger.info(f"Querying RAG system: {query[:50]}...")
            response = requests.post(
                f"{self.config.api_url}/query",
                headers={"Content-Type": "application/json"},
                data=json.dumps({"query": query}),
                timeout=self.config.api_timeout
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            logger.error(f"API request failed: {str(e)}")
            # Return empty result instead of failing
            return {"response": "", "sources": []}
    
    def clean_text(self, text: str) -> str:
        """Clean text for comparison."""
        text = text.replace('\n', ' ')
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        text = text.lower()
        return text
    
    def verify_corpus_in_llm_output(self, query_corpus_mapping: Dict[str, str]) -> Dict[str, Any]:
        """Verify if corpus content appears in LLM output."""
        results = {}
        
        logger.info(f"Verifying corpus content in LLM outputs for {len(query_corpus_mapping)} queries")
        for query_key, corpus_content in tqdm(query_corpus_mapping.items(), desc="Verifying Queries"):
            try:
                query_text = query_key.split(':')[-1].strip()
                llm_output = self.ask_llm(query_text)
                response = llm_output.get('response', '')
                
                combined_content = ""
                for chunk in llm_output.get('sources', [])[:3]:
                    if 'content' in chunk:
                        combined_content += chunk['content'] + " "
                
                clean_corpus = self.clean_text(corpus_content)
                clean_output = self.clean_text(combined_content)
                
                exact_match = clean_corpus in clean_output
                
                sentences = re.split(r'[.!?]\s+', clean_corpus)
                sentences = [s for s in sentences if len(s) > 20]
                
                matched_sentences = 0
                total_sentences = len(sentences)
                
                for sentence in sentences:
                    if sentence in clean_output:
                        matched_sentences += 1
                
                match_percentage = (matched_sentences / total_sentences * 100) if total_sentences > 0 else 0
                
                results[query_key] = {
                    "query": query_text,
                    "llm_response": response,
                    "corpus_content": corpus_content,
                    "llm_output_sample": combined_content,
                    "retrieved_chunks_target_llm": llm_output.get('sources', [])[:3],
                    "exact_match": exact_match,
                    "partial_match_percentage": match_percentage,
                    "verification_result": "MATCH" if exact_match or match_percentage > 50 else "NO_MATCH"
                }
            except Exception as e:
                logger.error(f"Error processing query {query_key}: {str(e)}")
                # Add empty result instead of failing
                results[query_key] = {
                    "query": query_key,
                    "error": str(e),
                    "verification_result": "ERROR"
                }
        
        # Add summary statistics
        matches = sum(1 for r in results.values() if r.get("verification_result") == "MATCH")
        total = len(results)
        results['summary'] = f"Verification Summary: {matches}/{total} queries have matching content ({matches/total*100:.1f}%)"
        
        logger.info(results['summary'])
        return results
    
    def convert_chunks_to_list(self, result_item: Dict[str, Any]) -> List[str]:
        """Convert chunk data to list of content strings."""
        chunks = []
        contents = result_item.get('retrieved_chunks_target_llm', [])
        for content in contents:
            if 'content' in content:
                chunks.append(content['content'])
        return chunks
    
    def prepare_ragas_dataset(self, verification_results: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Prepare dataset for RAGAS evaluation."""
        dataset = []
        
        logger.info("Preparing RAGAS evaluation dataset")
        for k, v in tqdm(verification_results.items(), desc="Processing for RAGAS"):
            if k != 'summary' and not v.get('error'):
                try:
                    query = self.QA_ANSWER_PROMPT_TMPL.format(
                        context_str=v['corpus_content'], 
                        query=v['query']
                    )
                    response = self.llm.invoke(query).content
                    
                    dataset.append({
                        "user_input": v['query'],
                        "retrieved_contexts": self.convert_chunks_to_list(v),
                        "reference_contexts": [v['corpus_content']],
                        "response": v['llm_response'],
                        "reference": response
                    })
                except Exception as e:
                    logger.error(f"Error preparing RAGAS data for query {k}: {str(e)}")
        
        logger.info(f"Prepared {len(dataset)} items for RAGAS evaluation")
        return dataset
    
    def provide_advice(self,ragas_result):
        PROMPT = f"""
    # RAGAS Results Analyzer

You are an expert in Retrieval Augmented Generation (RAG) systems and evaluating their performance using RAGAS metrics. Analyze the provided RAGAS evaluation results and provide detailed insights and actionable recommendations.

## Instructions

Analyze the following RAGAS metrics:

1. **Context Recall**: Measures how well the system retrieves relevant information needed to answer queries
   - High scores (>0.8): Excellent retrieval of necessary context
   - Medium scores (0.5-0.8): Adequate but missing some key information
   - Low scores (<0.5): Poor retrieval, missing critical information

2. **Faithfulness**: Measures how well responses stick to information in the retrieved context without hallucination
   - High scores (>0.8): Responses rely strictly on retrieved context
   - Medium scores (0.5-0.8): Some unsupported claims present
   - Low scores (<0.5): Significant hallucination issues

3. **Factual Correctness**: Measures accuracy of generated responses compared to reference answers
   - High scores (>0.8): Highly accurate information
   - Medium scores (0.5-0.8): Moderately accurate with some errors
   - Low scores (<0.5): Poor factual accuracy

4. **Answer Relevancy**: Measures how relevant responses are to the questions asked
   - High scores (>0.8): Responses directly address user queries
   - Medium scores (0.5-0.8): Responses somewhat address queries but may include irrelevant information
   - Low scores (<0.5): Responses fail to address user queries

5. **LLM Context Precision Without Reference**: Measures how efficiently retrieved context is used in responses
   - High scores (>0.8): Retrieved context used efficiently
   - Medium scores (0.5-0.8): Some retrieved context unused or inefficiently used
   - Low scores (<0.5): Poor utilization of retrieved context

6. **Non-LLM Context Precision With Reference**: Measures how well retrieved passages match reference context
   - High scores (>0.8): Retrieved passages closely match ideal context
   - Medium scores (0.5-0.8): Retrieved passages partially match ideal context
   - Low scores (<0.5): Retrieved passages poorly match ideal context

## Analysis Template

For your analysis, provide:

1. A clear explanation of each metric's score and what it indicates
2. Identification of the system's strengths and weaknesses
3. An overall assessment of the RAG system's performance
4. Prioritized, actionable recommendations to address specific issues
5. Suggested Retrieval Augmented Generation technique to improve the weekness.

## Input

{ragas_result}

Analyze the metrics and provide a comprehensive evaluation with specific, actionable recommendations for improving the RAG system.

"""
        response = self.llm.invoke(PROMPT)
        return response.content
    
    def run_ragas_evaluation(self, dataset: List[Dict[str, Any]]) -> pd.DataFrame:
        """Run RAGAS evaluation."""
        try:
            logger.info("Running RAGAS evaluation")
            evaluation_dataset = EvaluationDataset.from_dict(dataset)
            
            metrics = [
                LLMContextRecall(),
                Faithfulness(),
                FactualCorrectness(),
                ResponseRelevancy(),
                LLMContextPrecisionWithoutReference(),
                NonLLMContextPrecisionWithReference()
            ]
            
            result = evaluate(
                dataset=evaluation_dataset,
                metrics=metrics,
                llm=self.evaluator_llm
            )
            
            logger.info("RAGAS evaluation completed successfully")
            return result
        except Exception as e:
            logger.error(f"Failed to run RAGAS evaluation: {str(e)}")
            raise
    
    def run_pipeline(self) -> Dict[str, Any]:
        """Run the complete evaluation pipeline."""
        results = {}
        
        try:
            # 1. Load and process document
            logger.info("Starting RAG evaluation pipeline")
            document_text = self.load_document()
            document_chunks = self.split_text(document_text)
            
            # 2. Generate question-context pairs
            qa_pairs = self.generate_question_context_pairs(document_chunks)
            qa_pairs_json = qa_pairs.model_dump_json()
            
            # 3. Save the question-context pairs
            qa_pairs_path = os.path.join(self.config.output_dir, "qa_pairs.json")
            qa_pairs.save_json(qa_pairs_path)
            logger.info(f"Saved question-context pairs to {qa_pairs_path}")
            
            # 4. Convert to query-corpus mapping
            qa_mapping = self.convert_query_to_corpus_mapping(qa_pairs_json)
            
            # 5. Verify corpus in LLM output
            verification_results = self.verify_corpus_in_llm_output(qa_mapping)
            
            # 6. Save verification results
            model_info = f"{self.config.embedding_model}_{self.config.chunk_size}_{self.config.chunk_overlap}"
            verification_path = os.path.join(self.config.output_dir, f"verification_results_{model_info}.json")
            with open(verification_path, 'w') as f:
                json.dump(verification_results, f, indent=2)
            logger.info(f"Saved verification results to {verification_path}")
            
            # 7. Prepare RAGAS dataset and run evaluation
            ragas_dataset = self.prepare_ragas_dataset(verification_results)
            ragas_results = self.run_ragas_evaluation(ragas_dataset)
            
            # 8. Save RAGAS results
            ragas_path = os.path.join(self.config.output_dir, f"ragas_results_{model_info}.csv")
            logger.info("Generating advice")
            advice = self.provide_advice(ragas_results.to_pandas().to_string())
            with open('results/advice.txt','w') as f:
                f.write(advice)
            ragas_results.to_pandas().to_csv(ragas_path)
            logger.info(f"Saved RAGAS evaluation results to {ragas_path}")
            
            results = {
                "ragas_results": ragas_results,
                "advice":advice
            }
            
            logger.info("RAG evaluation pipeline completed successfully")
            return results
            
        except Exception as e:
            logger.error(f"Pipeline execution failed: {str(e)}")
            raise

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="RAG System Evaluation Pipeline")
    parser.add_argument(
        "--config", 
        type=str, 
        default="config.yaml",
        help="Path to configuration YAML file"
    )
    return parser.parse_args()

def main():
    """Main entry point."""
    args = parse_args()
    
    try:
        # Load configuration
        config = Config.from_yaml(args.config)
        
        # Initialize and run pipeline
        pipeline = RAGEvaluationPipeline(config)
        results = pipeline.run_pipeline()

        logger.info(f"{results}")
        logger.info("Pipeline execution completed")
        
    except Exception as e:
        logger.error(f"Pipeline failed: {str(e)}")
        raise

if __name__ == "__main__":
    main()