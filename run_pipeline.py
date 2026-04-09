import os
import argparse
import logging
from data_generator import generate_users
from rl_agent import run_rl_loop

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- PASTE YOUR API KEY HERE IF ENVIRONMENT VARIABLES AREN'T WORKING ---
API_KEY = ""
# ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Run the full RL Email Optimizer Pipeline")
    parser.add_argument("--users", type=int, default=100, help="Number of users to generate if users.csv is missing")
    parser.add_argument("--iterations", type=int, default=20, help="Number of RL interactions to simulate")
    
    args = parser.parse_args()
    
    # Try the hardcoded key first, then fall back to the environment variable
    api_key = API_KEY if API_KEY else os.environ.get("GEMINI_API_KEY")
    
    if not api_key:
        logging.error("CRITICAL: GEMINI_API_KEY is not set.")
        logging.error("Please paste your API key into the API_KEY variable at the top of run_pipeline.py")
        return

    users_file = "users.csv"
    if not os.path.exists(users_file):
        logging.info(f"{users_file} not found. Generating {args.users} synthetic users...")
        generate_users(api_key, total_count=args.users, output_file=users_file)
    else:
        logging.info(f"{users_file} found. Skipping data generation phase.")
        
    logging.info(f"Starting RL Loop for {args.iterations} iterations...")
    run_rl_loop(api_key, users_file=users_file, iterations=args.iterations)
    
    logging.info("Pipeline complete! Run `streamlit run app.py` to view the dashboard.")

if __name__ == "__main__":
    main()
