import requests

# This points to the API endpoint of the local ollama server
url = "http://localhost:11434/api/chat"
def run_prompt(prompt):

    instruction = "You are a calculator. Solve the math problem. Output only the number."
    payload = {
        "model": "llama3.2",
        "messages": [
            {"role": "system", "content": instruction},
            {"role": "user", "content": prompt}
        ],
        "stream": False
    }
    response = requests.post(url, json=payload)
    return response.json()["message"]["content"]

input = "input.txt"
output = "output.txt"
    
with open (input, "r") as f_in, open (output, "w") as f_out:
    for line in f_in:
        line = line.strip()
        result = run_prompt(line)
        f_out.write(result + "\n")


