# 🎯 OptiMail: RL Email Optimizer

OptiMail is an AI-driven marketing engine built for modern e-commerce. It uses **Reinforcement Learning (Contextual Bandits)** to abandon static A/B testing and automatically learn the optimal email subject line and tone for specific customer cohorts.

## 🚀 The Vision
Traditional marketing relies on A/B testing, which sends a blanket "Option A" or "Option B" to your entire dataset. OptiMail realizes that humans possess different psychologies. 

Instead of guessing, our AI Agent looks at a customer's specific metadata (Industry, Tech Savviness, Past Behavior) and dynamically chooses whether an "Urgency", "Social Proof", or "Benefit-Driven" tone is statistically most likely to result in a conversion based on **past memories**.

## 🧠 Architecture
This project is built mimicking a classical RL architecture using the Google Gemini API to drive the AI logic:

* **State:** A synthetic database of 100+ unique user personas.
* **Agent (Policy):** Given a State, the Gemini Agent picks an email marketing strategy (Action) using *Few-Shot Learning* from past successes.
* **Environment:** A secondary Gemini simulator acts as the human, determining if the chosen tone led to a *Click (+2)*, *Conversion (+10)*, or *Unsubscribe (-1)*.
* **Memory (Database):** The Action and Reward are continuously logged to a local SQLite database, allowing the Agent to constantly improve its accuracy over time.
* **Dashboard:** A real-time Streamlit UI connecting to the SQLite database to plot the Cumulative Reward progress and Industry Tone Heatmaps.

## 🛠️ Tech Stack
* **Language:** Python
* **AI Provider:** Google Gemini API (`genai`)
* **Database:** SQLite
* **Frontend:** Streamlit & Plotly Express
* **Data Handling:** Pandas

## 💻 How to Run Locally

### 1. Requirements
Make sure you have Python installed. You can install the dependencies using:
```bash
py -m pip install -r requirements.txt
```

### 2. Set API Key
Provide your Gemini API key in one of two ways:
* Edit `run_pipeline.py` and paste your key strictly into the `API_KEY=""` variable at the top.
* Or, set it in your environment: `$env:GEMINI_API_KEY="AIza..."`

### 3. Run the AI Pipeline
We must generate the synthetic dataset and allow the Agent to interact with the simulated users to build its memory:
```bash
py run_pipeline.py
```
*(Wait a few moments for the model to process all iterations).*

### 4. Boot the Dashboard
Once the database is populated, launch the interactive visualizer:
```bash
py -m streamlit run app.py
```

## 🌍 Real-World Deployment
To deploy this project to production, the "Environment Simulator" is replaced by real human interactions. The script connects to an ESP (like SendGrid) to send the AI's preferred email out to a live user. When the real user clicks a link (or unsubscribes), a Webhook fires back to our server, updating the RL Database and guiding tomorrow's marketing strategy!
