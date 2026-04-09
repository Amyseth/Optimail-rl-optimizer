import os
import json
import sqlite3
import random
import logging
import pandas as pd
import google.generativeai as genai

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

ACTIONS = {
    1: "Urgency (e.g., 'Only 2 hours left!')",
    2: "Social Proof (e.g., 'Join 5,000 others...')",
    3: "Benefit-Driven (e.g., 'Save $20 on your next order')"
}

class MemoryDB:
    def __init__(self, db_path="history.db"):
        self.conn = sqlite3.connect(db_path)
        self.cursor = self.conn.cursor()
        self.create_tables()

    def create_tables(self):
        self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS interactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT,
                industry TEXT,
                preferred_communication_style TEXT,
                action_id INTEGER,
                action_name TEXT,
                reward REAL
            )
        """)
        self.conn.commit()

    def insert_interaction(self, user, action_id, action_name, reward):
        self.cursor.execute("""
            INSERT INTO interactions (user_id, industry, preferred_communication_style, action_id, action_name, reward)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (user.get('user_id'), user.get('industry'), user.get('preferred_communication_style'), action_id, action_name, reward))
        self.conn.commit()

    def get_few_shot_examples(self, industry, limit=5):
        # Fetch best and worst past actions for context
        self.cursor.execute("""
            SELECT industry, action_name, reward 
            FROM interactions 
            WHERE industry = ? 
            ORDER BY reward DESC LIMIT ?
        """, (industry, limit))
        best = self.cursor.fetchall()

        self.cursor.execute("""
            SELECT industry, action_name, reward 
            FROM interactions 
            WHERE industry = ? 
            ORDER BY reward ASC LIMIT ?
        """, (industry, limit))
        worst = self.cursor.fetchall()
        
        return best, worst


class RLEnvironment:
    def __init__(self, api_key: str):
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel("gemini-2.5-flash")
    
    def simulate_user_behavior(self, user: dict, action_name: str) -> float:
        prompt = f"""
        You are an Environment User Simulator for an email campaign.
        User Profile: {json.dumps(user)}
        Email Strategy Applied: {action_name}
        
        Based on the user's profile characteristics (like preferred communication style, tech savviness, industry), 
        will they convert (+10 reward), just click (+2 reward), ignore (0 reward), or unsubscribe (-1 reward)?
        
        Output strictly in JSON format: {{ "outcome": "conversion" | "click" | "ignore" | "unsubscribe", "probability": 0.0-1.0 }}
        """
        try:
            response = self.model.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    response_mime_type="application/json",
                    temperature=0.3
                )
            )
            raw_text = response.text.strip()
            if raw_text.startswith("```json"):
                raw_text = raw_text[7:-3].strip()
            elif raw_text.startswith("```"):
                raw_text = raw_text[3:-3].strip()
            
            data = json.loads(raw_text)
            outcome = data.get("outcome", "ignore")
            
            if outcome == "conversion": return 10.0
            elif outcome == "click": return 2.0
            elif outcome == "unsubscribe": return -1.0
            else: return 0.0
            
        except Exception as e:
            logging.error(f"Error simulating behavior: {e}")
            return 0.0

class RLAgent:
    def __init__(self, api_key: str, db: MemoryDB):
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel("gemini-2.5-flash")
        self.db = db
        
    def select_action(self, user: dict) -> tuple:
        industry = user.get('industry')
        best, worst = self.db.get_few_shot_examples(industry)
        
        history_context = ""
        if best or worst:
            history_context += "Here is some past memory of what worked and didn't work for this industry:\\n"
            if best:
                history_context += "Best performing actions:\\n" + "\\n".join([f"- Action: {r[1]}, Reward: {r[2]}" for r in best]) + "\\n"
            if worst:
                history_context += "Worst performing actions:\\n" + "\\n".join([f"- Action: {r[1]}, Reward: {r[2]}" for r in worst]) + "\\n"
        
        prompt = f"""
        You are an RL Optimization Agent evaluating which email framing works best.
        State (User Profile): {json.dumps(user)}
        Goal: Maximize Conversion Reward (+10). Avoid unsubscriptions (-1).
        
        Available Actions:
        1. "Urgency" (e.g., "Only 2 hours left!")
        2. "Social Proof" (e.g., "Join 5,000 others...")
        3. "Benefit-Driven" (e.g., "Save $20 on your next order")
        
        {history_context}
        
        Task: Analyze the user's state (especially industry and preferred_communication_style), consider past memories (if any), and choose the best Action ID.
        Output format must be valid JSON: {{ "action_id": X, "reasoning": "Brief explanation" }}
        """
        
        try:
            response = self.model.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    response_mime_type="application/json",
                    temperature=0.5
                )
            )
            raw_text = response.text.strip()
            if raw_text.startswith("```json"):
                raw_text = raw_text[7:-3].strip()
            elif raw_text.startswith("```"):
                raw_text = raw_text[3:-3].strip()
            
            data = json.loads(raw_text)
            action_id = data.get("action_id", 3)  # default to benefit-driven
            if action_id not in ACTIONS:
                action_id = 3
                
            reasoning = data.get("reasoning", "")
            return action_id, ACTIONS[action_id], reasoning
            
        except Exception as e:
            logging.error(f"Error selecting action: {e}")
            # Fallback to random action
            action_id = random.choice(list(ACTIONS.keys()))
            return action_id, ACTIONS[action_id], "Fallback due to API error"

def run_rl_loop(api_key: str, users_file: str = "users.csv", iterations: int = 50):
    if not os.path.exists(users_file):
        logging.error(f"Users file {users_file} does not exist. Please run data_generator.py first.")
        return
        
    df = pd.read_csv(users_file)
    users = df.to_dict('records')
    
    if not users:
        logging.error("No users found in data file.")
        return

    db = MemoryDB()
    agent = RLAgent(api_key, db)
    environment = RLEnvironment(api_key)
    
    # We will sample sequential users from the dataset up to 'iterations', wrapping around if needed.
    for i in range(iterations):
        user = users[i % len(users)]
        logging.info(f"\\n--- Iteration {i+1}/{iterations} | User: {user['user_id']} ({user['industry']}) ---")
        
        # 1. Agent picks action
        action_id, action_name, reasoning = agent.select_action(user)
        logging.info(f"Agent Action: {action_name} | Reasoning: {reasoning}")
        
        # 2. Environment provides reward
        reward = environment.simulate_user_behavior(user, action_name)
        logging.info(f"Environment Reward: {reward}")
        
        # 3. Save to DB for learning
        db.insert_interaction(user, action_id, action_name, reward)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run RL Email Optimization Loop")
    parser.add_argument("--iterations", type=int, default=50, help="Number of interactions to simulate")
    args = parser.parse_args()
    
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        logging.error("GEMINI_API_KEY environment variable is not set.")
        exit(1)
        
    run_rl_loop(api_key, iterations=args.iterations)
