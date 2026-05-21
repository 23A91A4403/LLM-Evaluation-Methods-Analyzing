import json
import random

def generate_dataset():
    tasks = [
        {
            "instruction": "Write a Python function to check if a number is prime.",
            "ref": "def is_prime(n):\n    if n <= 1: return False\n    for i in range(2, int(n**0.5) + 1):\n        if n % i == 0: return False\n    return True",
            "a": "def prime(n):\n    for i in range(2, n):\n        if n % i == 0: return False\n    return n > 1",
            "b": "def check_prime(num):\n    return all(num % i != 0 for i in range(2, num)) if num > 1 else False"
        },
        {
            "instruction": "What are the three laws of thermodynamics?",
            "ref": "The laws are: 1. Energy cannot be created or destroyed. 2. The entropy of an isolated system always increases. 3. The entropy of a system approaches a constant value as temperature approaches absolute zero.",
            "a": "First law: conservation of energy. Second law: things get more chaotic (entropy). Third law: absolute zero means zero entropy.",
            "b": "Energy stays the same, heat flows from hot to cold, and you can't reach absolute zero. These laws govern how energy moves in the universe."
        },
        {
            "instruction": "Give advice on how to start a vegetable garden.",
            "ref": "To start a vegetable garden, choose a sunny spot with good soil, start with easy crops like tomatoes or lettuce, and ensure regular watering and weeding. Planning the layout and using compost will also help your plants thrive.",
            "a": "Find a sunny place in your yard and dig up the dirt. Plant some seeds and water them every day. It's best to start small so you don't get overwhelmed.",
            "b": "Gardening is great for your health. You should buy good seeds, use fertilizers, and make sure to protect your plants from pests like bugs and rabbits."
        }
    ]
    
    dataset = []
    for i in range(100):
        task_tmpl = random.choice(tasks)
        # Add some noise to make each entry unique
        instruction = task_tmpl["instruction"]
        if i > 2:
            instruction += f" [Variation {i}]"
            
        dataset.append({
            "example_id": i + 1,
            "instruction": instruction,
            "response_A": task_tmpl["a"] + (f" (Note: {i})" if i % 2 == 0 else ""),
            "response_B": task_tmpl["b"] + (f" (Extra: {i})" if i % 3 == 0 else ""),
            "reference_answer": task_tmpl["ref"]
        })
        
    with open('data/dataset.json', 'w') as f:
        json.dump(dataset, f, indent=2)

if __name__ == "__main__":
    generate_dataset()
