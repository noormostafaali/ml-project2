import hashlib
import pandas as pd
from sklearn.model_selection import train_test_split

def get_team_seed():
    # Your team IDs, sorted
    ids = sorted(["16001618", "16003727", "16005162"]) 
    concatenated_string = "_".join(ids) 
    seed = int(hashlib.sha256(concatenated_string.encode()).hexdigest(), 16) % 100000
    return seed

def load_and_split_data():
    seed = get_team_seed()
    print(f"Calculated Team Seed: {seed}")
    
    # Load data
    # Note: adjusting path assuming script is run from root or handled in notebook
    train_all = pd.read_csv("../data/train.csv") 
    test_X = pd.read_csv("../data/test.csv")
    
    # The ONLY seeded split
    train_df, val_df = train_test_split(train_all, test_size=0.20, random_state=seed)
    
    print(f"Train shape: {train_df.shape}")
    print(f"Validation shape: {val_df.shape}")
    print(f"Test shape: {test_X.shape}")
    
    return train_df, val_df, test_X

if __name__ == "__main__":
    load_and_split_data()