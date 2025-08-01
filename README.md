#  Language Tutor & Pronunciation Checker ReAct Agent

An interactive conversational agent for language learners and pronunciation help,
built with [LangGraph](https://github.com/langchain-ai/langgraph), [LangChain](https://github.com/langchain-ai/langchain), and [Streamlit](https://streamlit.io/).

---

##  Features

- **Learns, translates, and explains:**  
  - Retrieves definitions, example sentences, and etymology using Wikipedia.
  - Finds IPA pronunciation, syllable breakdowns, and video/audio demos using DuckDuckGo search.
  - Always synthesizes a clean, user-friendly "Final answer:" at the end.

- **Multi-step reasoning:**  
  The agent breaks the task into subtasks: translates, checks meaning, then finds pronunciation links or videos.

- **Robust two-tool agent:**  
  With Wikipedia and DuckDuckGo, you get factual, context-rich, and real-world results.

---

##  Project Structure

- `tutor_agent.py`: The LangGraph agent with reasoning, tool invocation, and prompt.
- `app.py`: Streamlit frontend for asking language/learning/pronunciation questions.
- `requirements.txt`: Install dependencies here.
- `.env.example`: Template for API keys (if any needed, e.g., OpenAI, etc).

---

## 🛠️ Installation

   ```bash

1. **Clone the Repo:**
   ```bash
   git clone https://github.com/Viswa-Prakash/Language_Tutor_Pronunciation_Agent.git
   cd Language_Tutor_Pronunciation_Agent

2. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt

3. **Run the Streamlit App:**
   ```bash
   streamlit run app.py

   ```

---

##  Usage

- **Ask questions:**  
  Open the Streamlit app in your browser and type your language/learning/pronunciation questions.

---

## Example Prompts
How do you say ‘delicious meal’ in Japanese, and can you break down the pronunciation with English syllables? Use IPA if possible.

Translate "good morning" to Mandarin, give IPA and syllable-by-syllable guide, and link to a video of native pronunciation.

What's the meaning of 'Schadenfreude' and how do I pronounce it in English and German?