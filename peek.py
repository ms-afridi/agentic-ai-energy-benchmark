"""Quick look at the most recent comparison experiment. Run from the project root:  python peek.py"""
import sqlite3

import pandas as pd

conn = sqlite3.connect("results/agentenergy.db")
exp = pd.read_sql("SELECT experiment_id FROM experiments WHERE kind='comparison' ORDER BY started_at DESC LIMIT 1", conn)
eid = exp.iloc[0, 0]
print("Experiment:", eid)
df = pd.read_sql(
    "SELECT task_id, system, llm_calls, agent_steps, retries, failed_attempts, task_success, "
    "exec_time_s, energy_wh, energy_type, total_tokens, llm_eval_s, error, energy_details_json "
    "FROM trials WHERE experiment_id = ?", conn, params=(eid,))
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 120)
print(df.drop(columns="energy_details_json").to_string())

print("\nEnergy readings per backend (Wh):")
import json
for _, r in df.iterrows():
    if r["energy_details_json"]:
        readings = {d["backend"]: d["energy_wh"] for d in json.loads(r["energy_details_json"])}
        print(f"  {r['system']:<14} {r['task_id']}  {readings}")

print("\nReviewer feedback / eval details (extra_json):")
ex = pd.read_sql("SELECT task_id, system, extra_json FROM trials WHERE experiment_id = ? AND system LIKE 'C_%'", conn, params=(eid,))
for _, r in ex.iterrows():
    print(f"  {r['task_id']}: {r['extra_json'][:400]}")