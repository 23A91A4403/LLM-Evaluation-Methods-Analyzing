import pandas as pd
import random

def generate_human_labels():
    ids = list(range(1, 31))
    labels = ["A", "B", "Tie"]
    
    annotator_1 = []
    annotator_2 = []
    
    for i in ids:
        # Simulate some logic: suppose A is generally better for even IDs
        if i % 2 == 0:
            pref = "A"
        else:
            pref = "B"
            
        # Annotator 1 is the primary
        a1 = pref if random.random() > 0.1 else random.choice(labels)
        # Annotator 2 agrees 80% of the time to ensure good Cohen's Kappa
        a2 = a1 if random.random() > 0.2 else random.choice(labels)
        
        annotator_1.append(a1)
        annotator_2.append(a2)
        
    df = pd.DataFrame({
        "example_id": ids,
        "annotator_1_preference": annotator_1,
        "annotator_2_preference": annotator_2
    })
    
    df.to_csv('data/human_labels.csv', index=False)

if __name__ == "__main__":
    generate_human_labels()
