import os
import json
import pandas as pd
import numpy as np

# Constant mappings and expected team list
TEAM_NAME_MAP = {
    "United States of America": "USA"
}

EXPECTED_TEAMS = {
    "Africa XI", "Asia XI", "Australia", "Bangladesh", "Bermuda", "Canada",
    "England", "Hong Kong", "ICC World XI", "India", "Ireland", "Jersey",
    "Kenya", "Namibia", "Nepal", "Netherlands", "New Zealand", "Oman",
    "Pakistan", "Papua New Guinea", "Scotland", "South Africa", "Sri Lanka",
    "United Arab Emirates", "United States of America", "West Indies", "Zimbabwe"
}

COMPOSITE_TEAMS = {"Africa XI", "Asia XI", "ICC World XI"}

def normalize_team(name):
    if name is None:
        return None
    return TEAM_NAME_MAP.get(name, name)

def main():
    # Use absolute paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    input_dir = os.path.join(base_dir, "data", "raw", "odis_male_json")
    output_file = os.path.join(base_dir, "data", "all_matches.csv")
    
    # Check if input directory exists
    if not os.path.exists(input_dir):
        print(f"Error: Input directory does not exist at {input_dir}")
        return

    parsed_rows = []
    failed_files = []
    composite_removed_count = 0
    
    # List and sort filenames to process consistently
    json_files = [f for f in os.listdir(input_dir) if f.endswith(".json")]
    
    print(f"Starting processing of {len(json_files)} files in {input_dir}...")
    
    for filename in json_files:
        filepath = os.path.join(input_dir, filename)
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                match_data = json.load(f)
            
            info = match_data.get("info", {})
            
            # 1. Date (use first date)
            dates = info.get("dates", [])
            if not dates:
                raise ValueError("No dates field present in match info.")
            date_str = dates[0]
            
            # 2. Teams
            teams = info.get("teams", [])
            if len(teams) < 2:
                raise ValueError(f"Expected at least 2 teams, found {len(teams)}: {teams}")
            raw_team1, raw_team2 = teams[0], teams[1]
            
            # Typo/Variant checking against EXPECTED_TEAMS (before normalization)
            for t in [raw_team1, raw_team2]:
                if t not in EXPECTED_TEAMS:
                    print(f"Warning: Unexpected team name found in {filename}: '{t}'")
            
            # Filter out composite teams
            if raw_team1 in COMPOSITE_TEAMS or raw_team2 in COMPOSITE_TEAMS:
                composite_removed_count += 1
                continue
            
            # Normalize team names
            team1 = normalize_team(raw_team1)
            team2 = normalize_team(raw_team2)
            
            # 3. Toss winner & decision
            toss = info.get("toss", {})
            raw_toss_winner = toss.get("winner")
            if raw_toss_winner not in EXPECTED_TEAMS and raw_toss_winner is not None:
                print(f"Warning: Unexpected toss winner team name found in {filename}: '{raw_toss_winner}'")
            toss_winner = normalize_team(raw_toss_winner)
            toss_decision = toss.get("decision")
            
            # 4. Venue
            venue = info.get("venue")
            
            # 5. Outcome & Margins
            outcome = info.get("outcome", {})
            raw_winner = outcome.get("winner")
            if raw_winner is not None:
                if raw_winner not in EXPECTED_TEAMS:
                    print(f"Warning: Unexpected winner team name found in {filename}: '{raw_winner}'")
                winner = normalize_team(raw_winner)
                result_type = "normal"
            else:
                winner = None
                result = outcome.get("result")
                if result == "tie":
                    result_type = "tie"
                elif result == "no result":
                    result_type = "no_result"
                else:
                    result_type = "unknown"
            
            # Margins
            by = outcome.get("by", {})
            if "runs" in by:
                margin_type = "runs"
                margin_value = int(by["runs"])
            elif "wickets" in by:
                margin_type = "wickets"
                margin_value = int(by["wickets"])
            else:
                margin_type = "NA"
                margin_value = np.nan
            
            parsed_rows.append({
                "date": date_str,
                "team1": team1,
                "team2": team2,
                "winner": winner,
                "venue": venue,
                "toss_winner": toss_winner,
                "toss_decision": toss_decision,
                "result_type": result_type,
                "margin_type": margin_type,
                "margin_value": margin_value
            })
            
        except Exception as e:
            failed_files.append((filename, str(e)))
            
    # Convert to DataFrame
    df = pd.DataFrame(parsed_rows)
    
    # If we have rows, sort chronologically by date
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values(by="date", ascending=True)
        # Format date back to string for clean CSV output
        df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    
    # Save to CSV
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    df.to_csv(output_file, index=False)
    
    # Summary reporting
    print("\n" + "="*40)
    print("PROCESSING SUMMARY")
    print("="*40)
    print(f"Total matches parsed and kept: {len(df)}")
    if not df.empty:
        print(f"Date range: {df['date'].min()} to {df['date'].max()}")
        
        # Get all unique normalized team names in kept matches
        all_kept_teams = set(df["team1"].unique()).union(set(df["team2"].unique()))
        print(f"Number of distinct teams: {len(all_kept_teams)}")
    else:
        print("Date range: N/A")
        print("Number of distinct teams: 0")
        
    print(f"Matches involving composite teams removed: {composite_removed_count}")
    print(f"Number of matches that failed to parse: {len(failed_files)}")
    
    if failed_files:
        print("\nFailed files detail:")
        for fname, err in failed_files:
            print(f"  - {fname}: {err}")
    print("="*40)

if __name__ == "__main__":
    main()
