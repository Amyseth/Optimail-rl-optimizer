import os
import json
import logging
import pandas as pd
import google.generativeai as genai

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def generate_user_batch(model: genai.GenerativeModel, batch_size: int) -> list:
    prompt = f"""
    Generate a JSON list of exactly {batch_size} synthetic user personas for an e-commerce brand. 
    Fields required for each user: 
    - user_id (string, unique like "USR_123")
    - industry (string, e.g., Healthcare, Tech, Retail, Finance, Education)
    - tech_savviness (integer, 1-10)
    - last_purchase_days_ago (integer)
    - avg_open_rate (float between 0.0 and 1.0)
    - preferred_communication_style (string: either "Formal", "Punchy", or "Emoji-heavy")
    
    Output strictly only valid JSON format (a list of objects). Do not include any markdown format like ```json ... ```.
    """
    
    response = model.generate_content(
        prompt,
        generation_config=genai.GenerationConfig(
            response_mime_type="application/json",
            temperature=0.7
        )
    )
    
    try:
        # Strip potential leftover markdown just in case, though mime type should enforce valid json
        raw_text = response.text.strip()
        if raw_text.startswith("```json"):
            raw_text = raw_text[7:-3].strip()
        elif raw_text.startswith("```"):
            raw_text = raw_text[3:-3].strip()
            
        data = json.loads(raw_text)
        if isinstance(data, list):
            return data
        else:
            logging.error("Generated data is not a list.")
            return []
    except json.JSONDecodeError as e:
        logging.error(f"Failed to parse JSON: {e}")
        logging.error(f"Raw output: {response.text}")
        return []

def generate_users(api_key: str, total_count: int = 500, batch_size: int = 100, output_file: str = "users.csv"):
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-2.5-flash")
    
    all_users = []
    
    iterations = (total_count + batch_size - 1) // batch_size
    
    for i in range(iterations):
        logging.info(f"Generating batch {i+1}/{iterations}...")
        users = generate_user_batch(model, batch_size)
        
        # Make user_ids unique across batches
        for idx, u in enumerate(users):
            u['user_id'] = f"USR_{len(all_users) + idx + 1:04d}"
            
        all_users.extend(users)
        
    df = pd.DataFrame(all_users)
    df.to_csv(output_file, index=False)
    logging.info(f"Successfully generated {len(df)} users and saved to {output_file}.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Generate synthetic user dataset")
    parser.add_argument("--count", type=int, default=100, help="Number of users to generate (default: 100)")
    parser.add_argument("--output", type=str, default="users.csv", help="Output file path (default: users.csv)")
    
    args = parser.parse_args()
    
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        logging.error("GEMINI_API_KEY environment variable is not set. Please set it before running.")
        exit(1)
        
    generate_users(api_key, total_count=args.count, batch_size=min(100, args.count), output_file=args.output)
