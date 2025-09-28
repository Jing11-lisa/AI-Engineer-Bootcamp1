```mermaid
flowchart TB
    subgraph Question Generation
        Q1[Document Chunks] --> Q2[Generate Questions]
        Q2 --> Q3[Question-Context Dataset]
    end

    subgraph RAG Evaluation
        Q3 --> B[RAG System Query]
        B --> C[Verify Corpus in Response]
    end

    subgraph RAGAS Metrics
        C --> D[Run RAGAS Evaluation]
        D --> E[Generate Metrics Report]
    end

    subgraph Metrics
        E --> M1[Context Recall]
        E --> M2[Faithfulness]
        E --> M3[Factual Correctness]
        E --> M4[Response Relevancy]
        E --> M5[Context Precision]
    end

    subgraph Output
        M1 --> N[Analysis & Recommendations]
        M2 --> N
        M3 --> N
        M4 --> N
        M5 --> N
    end

    style Question Generation fill:#f9ebea
    style RAG Evaluation fill:#fff2cc
    style RAGAS Metrics fill:#dae8fc
    style Metrics fill:#d4e8d4
    style Output fill:#ffe6cc
```