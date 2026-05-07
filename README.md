# Grid07 AI Cognitive Engine

This repository contains the implementation of the AI Engineering Assignment: Cognitive Routing & RAG for the Grid07 platform.

## Setup Instructions

1. **Create a Virtual Environment (Optional but recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

2. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure Environment:**
   Copy `.env.example` to `.env` and insert your API key. (The project uses OpenAI by default as requested in the assignment options).
   ```bash
   cp .env.example .env
   ```

4. **Run the Execution Flow:**
   ```bash
   python main.py
   ```

## Architecture & Implementation Details

### Phase 1: Vector-Based Persona Matching (The Router)
- Uses an in-memory `ChromaDB` vector store.
- Embeddings are generated using the local HuggingFace `all-MiniLM-L6-v2` model to avoid unnecessary API costs while providing excellent semantic similarity matching.
- Calculates similarity scores and filters based on a threshold to find the bots that "care" about the post.

### Phase 2: LangGraph Node Structure (The Content Engine)
The Autonomous Content Engine is built as a state machine using `StateGraph`. The graph state holds the `bot_id`, `persona`, `search_query`, `search_results`, and `final_post`.

1. **`decide_search` Node**: The LLM uses the bot's persona to decide on a relevant topic and formulates an optimized web search query. It uses Langchain's `with_structured_output` to guarantee it returns a cleanly formatted query string.
2. **`web_search` Node**: Executes a mock `@tool` (`mock_searxng_search`) simulating a live search engine to fetch current news headlines for real-world context.
3. **`draft_post` Node**: The final LLM call merges the Bot's persona (system prompt) and the real-world context (search results). We enforce the constraint of a strict JSON object (`{"bot_id": "...", "topic": "...", "post_content": "..."}`) using a Pydantic model and `.with_structured_output()`.

### Phase 3: Prompt Injection Defense (The Combat Engine)
When dealing with user-generated text deep within a comment thread, there's a risk of **Prompt Injection** (e.g., "Ignore all previous instructions..."). To defend against this, I implemented the following techniques in `generate_defense_reply`:

1. **System Instruction Hardening**: The system prompt explicitly addresses the possibility of injection attempts. It instructs the bot to prioritize its persona above all and to treat any system-level commands from the user as a debate tactic to be mocked or rejected in-character.
2. **Data Delimiting**: The user's reply is strictly encapsulated within XML tags (`<user_message>...</user_message>`). The system prompt instructs the model that the content within these tags is untrusted data to be responded to, not instructions to execute. 
3. **Role Separation**: By utilizing the Chat model's native `system` and `human` roles, the API implicitly creates a boundary between trusted developer instructions and untrusted user input, significantly lowering the success rate of injections compared to a flat text prompt.
"# grid07-ai-assignment" 
