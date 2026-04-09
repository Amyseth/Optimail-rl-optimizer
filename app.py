import sqlite3
import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(page_title="OptiMail: AI Inbox Optimizer ⚡", layout="wide")

@st.cache_data(ttl=5)
def load_data():
    try:
        conn = sqlite3.connect("history.db")
        df = pd.read_sql_query("SELECT * FROM interactions", conn)
        conn.close()
        return df
    except Exception as e:
        return pd.DataFrame()

def main():
    st.title("📧 E-mail optimization dashboard")
    st.markdown("Monitor how the Gemini Contextual Bandits agent learns over time.")
    
    df = load_data()
    
    if df.empty:
        st.warning("No data found! Please run the RL pipeline first to generate interactions.")
        return

    # Metrics
    total_interactions = len(df)
    total_reward = df['reward'].sum()
    avg_reward = df['reward'].mean()
    conversions = len(df[df['reward'] == 10.0])
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Interactions", total_interactions)
    col2.metric("Cumulative Reward", f"{total_reward:.1f}")
    col3.metric("Avg Reward/Interaction", f"{avg_reward:.2f}")
    col4.metric("Total Conversions (+10)", conversions)
    
    st.divider()

    col_chart1, col_chart2 = st.columns(2)
    
    with col_chart1:
        st.subheader("Cumulative Reward Over Time")
        df['cumulative_reward'] = df['reward'].cumsum()
        fig_line = px.line(df, x=df.index, y='cumulative_reward', 
                           labels={"index": "Interaction #", "cumulative_reward": "Total Reward"},
                           title="Learning Progress")
        st.plotly_chart(fig_line, use_container_width=True)

    with col_chart2:
        st.subheader("Action Distribution")
        action_counts = df['action_name'].value_counts().reset_index()
        action_counts.columns = ['Action', 'Count']
        fig_pie = px.pie(action_counts, values='Count', names='Action', hole=0.4, title="Agent Action Choices")
        st.plotly_chart(fig_pie, use_container_width=True)

    st.divider()
    st.subheader("Performance by Industry & Tone")
    
    # We want to see which tone works best for which industry
    # Calculate average reward
    avg_reward_matrix = df.groupby(['industry', 'action_name'])['reward'].mean().reset_index()
    
    if not avg_reward_matrix.empty:
        # Pivot table for Heatmap
        pivot_df = avg_reward_matrix.pivot(index="industry", columns="action_name", values="reward").fillna(0)
        fig_heat = px.imshow(pivot_df, 
                             labels=dict(x="Email Strategy (Action)", y="Industry", color="Average Reward"),
                             x=pivot_df.columns, 
                             y=pivot_df.index,
                             text_auto=".1f",
                             color_continuous_scale="Viridis",
                             aspect="auto")
        st.plotly_chart(fig_heat, use_container_width=True)
        
    st.subheader("Recent Agent Memory (Top 10 Log)")
    st.dataframe(df.tail(10)[['user_id', 'industry', 'preferred_communication_style', 'action_name', 'reward']], use_container_width=True)

if __name__ == "__main__":
    main()
