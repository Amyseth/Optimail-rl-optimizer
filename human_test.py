import os
from rl_agent import RLAgent, MemoryDB
from run_pipeline import API_KEY

def manual_test():
    api_key = API_KEY if API_KEY else os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("CRITICAL: GEMINI_API_KEY is missing in run_pipeline.py!")
        return

    db = MemoryDB()
    agent = RLAgent(api_key, db)

    print("\n" + "="*50)
    print(" 🤖 OptiMail: Human-in-the-Loop Real Test ")
    print("="*50 + "\n")
    
    industry = input("1. What industry does your friend work in? (e.g., Tech, Healthcare, Finance): ").strip()
    style = input("2. What is their vibe? (Formal, Punchy, Emoji-heavy): ").strip()

    # Create the State
    user = {
        "user_id": "REAL_HUMAN_001",
        "industry": industry,
        "preferred_communication_style": style,
        "tech_savviness": 8,
        "last_purchase_days_ago": 2,
        "avg_open_rate": 0.5
    }

    print("\n🧠 Agent is analyzing past database memory and considering the human...")
    action_id, action_name, reasoning = agent.select_action(user)

    print("\n" + "*"*50)
    print(f"🎯 THE AI RECOMMENDS TONE: {action_name.upper()}")
    print(f"💡 AI Reasoning: {reasoning}")
    print("*"*50)
    
    print("\n➡️  YOUR ACTION: Go text or email your friend using that exact tone!")
    print("Wait for their response...\n")
    
    outcome = input("Did they reply positively / click your link? (y/n/unsubscribe): ").strip().lower()

    if outcome == 'y':
        reward = 10.0
        print("\n💰 SUCCESS! +10 Reward Granted.")
    elif outcome == 'unsubscribe' or outcome == 'blocked':
        reward = -1.0
        print("\n🗑️ They hated it. -1 Penalty Applied.")
    else:
        reward = 0.0
        print("\n🤷 Ignored. 0 Reward Granted.")

    # You act as the environment!
    db.insert_interaction(user, action_id, action_name, reward)
    
    print("✅ Database Memory updated! The AI will remember this exact interaction forever.")
    print("You can see this new dot on your Streamlit Dashboard!")

if __name__ == "__main__":
    manual_test()
