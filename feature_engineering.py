import os
import pandas as pd
import numpy as np

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    input_file = os.path.join(base_dir, "data", "all_matches.csv")
    output_file = os.path.join(base_dir, "data", "match_features.csv")
    
    if not os.path.exists(input_file):
        print(f"Error: Input file {input_file} does not exist.")
        return
        
    df = pd.read_csv(input_file)
    
    # Sort chronologically by date and reset index
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values(by='date', ascending=True).reset_index(drop=True)
    
    # Running states
    elo = {}            # team -> current Elo rating
    recent_form = {}     # team -> list of recent results (max len 10)
    matches_played = {}  # team -> count of matches played
    head2head = {}      # (teamA, teamB) -> list of head-to-head match results for teamA
    
    # Elo achievements
    min_elo_seen = 1500.0
    max_elo_seen = 1500.0
    
    features = []
    
    # Group matches by date and process chronologically
    grouped = df.groupby('date', sort=True)
    
    for date, group in grouped:
        day_features = []
        
        # 1. Record features for all matches on this date (using state before this date)
        for idx, row in group.iterrows():
            team1 = row['team1']
            team2 = row['team2']
            winner = row['winner']
            result_type = row['result_type']
            
            # Lookup ratings
            elo1 = elo.get(team1, 1500.0)
            elo2 = elo.get(team2, 1500.0)
            
            # Lookup matches played
            mp1 = matches_played.get(team1, 0)
            mp2 = matches_played.get(team2, 0)
            
            # Lookup form (win rate of last 10, default to 0.5 if no matches played)
            form_list1 = recent_form.get(team1, [])
            form1 = np.mean(form_list1) if form_list1 else 0.5
            
            form_list2 = recent_form.get(team2, [])
            form2 = np.mean(form_list2) if form_list2 else 0.5
            
            # Lookup Head-to-Head win rate
            h2h_list = head2head.get((team1, team2), [])
            h2h_rate = np.mean(h2h_list) if h2h_list else 0.5
            
            # Calculate difference features
            elo_diff = elo1 - elo2
            form_diff = form1 - form2
            exp_diff = mp1 - mp2
            
            # Calculate target label (team1_won)
            # NaN for tie or no_result
            if result_type in ['tie', 'no_result'] or pd.isna(winner):
                t1_won = np.nan
            elif winner == team1:
                t1_won = 1.0
            elif winner == team2:
                t1_won = 0.0
            else:
                t1_won = np.nan
                
            day_features.append({
                'index': idx,
                'team1_elo': elo1,
                'team2_elo': elo2,
                'team1_form': form1,
                'team2_form': form2,
                'team1_matches_played': mp1,
                'team2_matches_played': mp2,
                'elo_diff': elo_diff,
                'form_diff': form_diff,
                'experience_diff': exp_diff,
                'head2head_team1_winrate': h2h_rate,
                'team1_won': t1_won
            })
            
        # 2. Update running states after recording all features for this date
        for item in day_features:
            row = group.loc[item['index']]
            team1 = row['team1']
            team2 = row['team2']
            winner = row['winner']
            result_type = row['result_type']
            
            elo1 = elo.get(team1, 1500.0)
            elo2 = elo.get(team2, 1500.0)
            
            # Determine actual outcome for Elo and form updates
            if result_type in ['tie', 'no_result'] or pd.isna(winner):
                actual_result_1 = 0.5
                actual_result_2 = 0.5
            elif winner == team1:
                actual_result_1 = 1.0
                actual_result_2 = 0.0
            elif winner == team2:
                actual_result_1 = 0.0
                actual_result_2 = 1.0
            else:
                actual_result_1 = 0.5
                actual_result_2 = 0.5
                
            # Expected Elo
            expected_1 = 1.0 / (1.0 + 10.0**((elo2 - elo1) / 400.0))
            expected_2 = 1.0 / (1.0 + 10.0**((elo1 - elo2) / 400.0))
            
            # New Elo calculations with K=20
            new_elo1 = elo1 + 20.0 * (actual_result_1 - expected_1)
            new_elo2 = elo2 + 20.0 * (actual_result_2 - expected_2)
            
            elo[team1] = new_elo1
            elo[team2] = new_elo2
            
            # Track global min/max Elo ratings
            min_elo_seen = min(min_elo_seen, new_elo1, new_elo2)
            max_elo_seen = max(max_elo_seen, new_elo1, new_elo2)
            
            # Update recent form list (max 10 matches)
            recent_form.setdefault(team1, []).append(actual_result_1)
            recent_form[team1] = recent_form[team1][-10:]
            
            recent_form.setdefault(team2, []).append(actual_result_2)
            recent_form[team2] = recent_form[team2][-10:]
            
            # Update matches played count
            matches_played[team1] = matches_played.get(team1, 0) + 1
            matches_played[team2] = matches_played.get(team2, 0) + 1
            
            # Update Head-to-Head win rate history
            head2head.setdefault((team1, team2), []).append(actual_result_1)
            head2head.setdefault((team2, team1), []).append(actual_result_2)
            
        features.extend(day_features)
        
    # Build final DataFrame
    features_df = pd.DataFrame(features)
    # Sort back to original chronological order to align with df
    features_df = features_df.sort_values(by='index').drop(columns=['index']).reset_index(drop=True)
    
    # Format date column as string representation
    df['date'] = df['date'].dt.strftime('%Y-%m-%d')
    
    identifying_cols = ['date', 'team1', 'team2', 'winner', 'result_type']
    out_df = pd.concat([df[identifying_cols], features_df], axis=1)
    
    # Save output CSV
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    out_df.to_csv(output_file, index=False)
    print(f"Features saved successfully to: {output_file}")
    
    # Summary calculation
    nan_target_count = out_df['team1_won'].isna().sum()
    sorted_final_elo = sorted(elo.items(), key=lambda x: x[1], reverse=True)
    
    print("\n" + "="*40)
    print("FEATURE ENGINEERING SUMMARY")
    print("="*40)
    print(f"Total matches processed: {len(out_df)}")
    print(f"Matches with NaN target (ties/no-results): {nan_target_count}")
    print(f"Min Elo reached by any team: {min_elo_seen:.2f}")
    print(f"Max Elo reached by any team: {max_elo_seen:.2f}")
    print("\nTop 5 teams by final Elo rating:")
    for idx, (team, rating) in enumerate(sorted_final_elo[:5], 1):
        print(f"  {idx}. {team}: {rating:.2f}")
    print("="*40)

if __name__ == '__main__':
    main()
