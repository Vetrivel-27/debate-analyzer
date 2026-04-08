# Debate Analyzer

Debate Analyzer is a real-time, Natural Language Processing system that analyzes live debates and conversations. It processes text and audio inputs to understand arguments, detect the speaker's stance, discover topics, and automatically generate counter-arguments.

## Key Features

* **Argument Mining**: Identifies and extracts key claims and premises from the conversation.
* **Stance Detection**: Analyzes whether a speaker is supporting, opposing, or taking a neutral position on a topic.
* **Topic Modeling**: Automatically groups and categorizes different arguments logically.
* **Voice to Text**: Transcribes spoken audio into text for immediate analysis.
* **Counter Argument Generation**: Uses large language models (via Groq) to formulate intelligent responses to arguments.
* **Knowledge Graph Integration**: Stores the multi-turn conversation and connects the context points using a Neo4j database.
* **Interactive Dashboard**: A user interface built with Streamlit to visualize the debate analysis in real time.
* **Backend Service**: A robust API built with FastAPI that processes all the data inputs.

## Technologies Used

* Language: Python 3
* Backend Framework: FastAPI
* Frontend UI: Streamlit
* Machine Learning: PyTorch, Transformers, SentenceTransformers, BERTopic
* Large Language Model: Groq API
* Databases: Neo4j (Graph Database), PostgreSQL (Vector Search)

## Installation

1. Create a Python virtual environment:
   ```bash
   python -m venv venv
   ```

2. Activate the virtual environment:
   * On Windows: `venv\Scripts\activate`
   * On macOS or Linux: `source venv/bin/activate`

3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Configure your environment variables:
   Copy the `.`env.example file and name it `.env`. Open `.env` and configure your API keys, including your Groq API key and Neo4j database credentials.

## Usage

You need to run both the API backend and the Streamlit dashboard for the full expected experience.

1. Start the FastAPI system:
   ```bash
   python run_api.py
   ```
   This command starts the backend service on port 8000.

2. Start the Streamlit Dashboard in a new terminal (make sure the virtual environment is activated):
   ```bash
   streamlit run app/dashboard.py
   ```
   This will open the visual dashboard in your web browser where you can interact with the Debate Analyzer.

## Architecture Structure

* `/api` contains the FastAPI routing and server files.
* `/app` contains the Streamlit visual application code.
* `/core` holds the main machine learning and logic components, such as argument mining and topic modeling.
* `/data` contains any local datasets or output logic.
* `/infra` comprises infrastructure configuration, like Dockerfiles.
* `/models` provides model definitions and weights storage.
* `/tests` contains the unit test suite for the pipeline logic.
