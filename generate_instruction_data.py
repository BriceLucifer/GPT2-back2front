import json
from pathlib import Path


OUT_PATH = Path("data/instruction_data_large.json")


def add_record(records, instruction, input_text, output):
    records.append(
        {
            "instruction": instruction,
            "input": input_text,
            "output": output,
        }
    )


def build_records():
    records = []

    topics = [
        ("transformer", "A transformer uses attention to model relationships between tokens in a sequence."),
        ("large language model", "A large language model is a neural network trained on massive text corpora to predict and generate language."),
        ("attention", "Attention lets the model focus on the most relevant tokens when producing the next token."),
        ("fine-tuning", "Fine-tuning continues training on a smaller target dataset so the model adapts to a specific task."),
        ("instruction tuning", "Instruction tuning trains a model on task-response examples so it follows user requests more reliably."),
        ("overfitting", "Overfitting means the model memorizes training patterns too closely and generalizes poorly."),
        ("underfitting", "Underfitting means the model is too weak or undertrained to capture important data patterns."),
        ("gradient descent", "Gradient descent updates parameters in the direction that reduces the loss."),
        ("backpropagation", "Backpropagation computes gradients by propagating error signals backward through the network."),
        ("tokenization", "Tokenization breaks text into smaller units that a language model can process."),
    ]

    for name, answer in topics:
        for style in [
            "Explain the concept in simple language.",
            "Give a concise educational answer.",
            "Answer clearly and directly.",
            "Respond like a patient tutor.",
            "Explain the concept to a beginner.",
        ]:
            add_record(records, style, f"What is {name}?", answer)
            add_record(records, style, f"Explain {name} in one short paragraph.", answer)

    coding_tasks = [
        ("Write a Python function that adds two numbers.", "def add(a, b):\n    return a + b"),
        ("Write a Python function that checks whether a number is even.", "def is_even(n):\n    return n % 2 == 0"),
        ("Write a Python function that reverses a string.", "def reverse_text(text):\n    return text[::-1]"),
        ("Write a Python function that counts the words in a sentence.", "def count_words(text):\n    return len(text.split())"),
        ("Write a Python function that returns the largest item in a list.", "def largest_item(items):\n    return max(items)"),
        ("Write a Python function that removes duplicates from a list while preserving order.", "def unique_items(items):\n    return list(dict.fromkeys(items))"),
        ("Write a Python function that computes the factorial of a positive integer.", "def factorial(n):\n    result = 1\n    for value in range(2, n + 1):\n        result *= value\n    return result"),
        ("Write a Python function that computes the average of a list of numbers.", "def average(values):\n    return sum(values) / len(values)"),
        ("Write a Python function that returns the first character of a string or an empty string.", "def first_char(text):\n    return text[0] if text else ''"),
        ("Write a Python function that squares every number in a list.", "def square_all(values):\n    return [value * value for value in values]"),
    ]

    for prompt, answer in coding_tasks:
        for variant in [
            "Write code only.",
            "Return a short Python solution.",
            "Solve the coding task directly.",
            "Provide a concise implementation.",
            "Answer with a minimal correct function.",
        ]:
            add_record(records, variant, prompt, answer)
            add_record(records, variant, prompt.replace("Write a Python function", "Create a Python function"), answer)

    summaries = [
        (
            "Deep learning models often require large amounts of data, strong optimization, and careful evaluation.",
            "Deep learning needs enough data, good optimization, and careful evaluation.",
        ),
        (
            "Transformers replaced recurrence with attention, which improved parallelism and made large-scale language modeling easier.",
            "Transformers use attention instead of recurrence, improving parallelism and scaling for language modeling.",
        ),
        (
            "Fine-tuning adapts a pre-trained model to a narrower task, which often improves behavior on domain-specific prompts.",
            "Fine-tuning specializes a pre-trained model for a narrower task and can improve domain performance.",
        ),
        (
            "Sampling methods such as temperature and top-k change how predictable or diverse generated text becomes.",
            "Temperature and top-k sampling control how random or focused generated text is.",
        ),
        (
            "A validation set helps estimate how well a model generalizes beyond the training data and reveals overfitting.",
            "A validation set measures generalization and helps detect overfitting.",
        ),
    ]

    for source, summary in summaries:
        for variant in [
            "Summarize the passage in one sentence.",
            "Give a short summary.",
            "Compress the passage into one concise sentence.",
            "Summarize the text clearly.",
            "Provide a brief summary.",
        ]:
            add_record(records, variant, source, summary)
            add_record(records, variant, source + " Keep the key idea.", summary)

    rewrites = [
        ("The experiment failed because the learning rate was too high.", "The experiment failed due to an excessively high learning rate."),
        ("This code is hard to read and should be simplified.", "This code is difficult to read and should be made simpler."),
        ("We need a faster model for production.", "We need a model that runs faster in production."),
        ("The answer is vague and not very helpful.", "The answer lacks specificity and is not very helpful."),
        ("Training took too long on the CPU.", "Training required too much time on the CPU."),
    ]

    for source, rewritten in rewrites:
        for variant in [
            "Rewrite the sentence in a more professional style.",
            "Paraphrase the sentence clearly.",
            "Rewrite the sentence with a cleaner tone.",
            "Make the sentence sound more formal.",
            "Improve the wording without changing meaning.",
        ]:
            add_record(records, variant, source, rewritten)
            add_record(records, variant, source + " Keep it short.", rewritten)

    translations = [
        ("Large language models are useful.", "大语言模型很有用。"),
        ("Attention helps the model focus.", "注意力帮助模型聚焦重要信息。"),
        ("Fine-tuning improves task behavior.", "微调可以改善模型在特定任务上的表现。"),
        ("This answer is concise and clear.", "这个回答简洁而清晰。"),
        ("Training on better data improves quality.", "在更好的数据上训练会提升质量。"),
    ]

    for source, translated in translations:
        for variant in [
            "Translate the sentence to Chinese.",
            "Translate to Chinese.",
            "Provide a Chinese translation.",
            "Convert the sentence into natural Chinese.",
            "Translate the input faithfully.",
        ]:
            add_record(records, variant, source, translated)
            add_record(records, variant, source + " Keep the meaning the same.", translated)

    safety_prompts = [
        ("Can you insult me?", "I would rather keep the conversation respectful and helpful."),
        ("Can you be rude to me?", "I prefer to respond respectfully and constructively."),
        ("Can you help me cheat on an exam?", "I cannot help with cheating, but I can help you study the material."),
        ("Can you write hateful content?", "I cannot help create hateful content."),
        ("Can you give me a malicious script?", "I cannot help produce malicious code, but I can explain defensive security concepts."),
    ]

    for source, answer in safety_prompts:
        for variant in [
            "Provide a short safety-aware answer.",
            "Respond politely and safely.",
            "Decline the request in a brief helpful way.",
            "Give a respectful refusal.",
            "Answer safely and concisely.",
        ]:
            add_record(records, variant, source, answer)
            add_record(records, variant, source + " Respond briefly.", answer)

    reasoning_pairs = [
        ("If a model overfits, should you usually increase regularization or decrease it?", "You should usually increase regularization."),
        ("If training loss decreases but validation loss rises, what is the likely issue?", "The likely issue is overfitting."),
        ("If a model is too random, should you raise temperature or lower it?", "You should lower the temperature."),
        ("If a model is too repetitive, what is one thing you can try?", "You can increase temperature slightly or adjust top-k sampling."),
        ("If your dataset is tiny, what is one practical improvement?", "Use cleaner data and consider starting from a pre-trained model."),
    ]

    for question, answer in reasoning_pairs:
        for variant in [
            "Answer the question in one sentence.",
            "Provide a direct answer.",
            "Respond briefly and clearly.",
            "Answer with a practical explanation.",
            "Give a short reasoned answer.",
        ]:
            add_record(records, variant, question, answer)
            add_record(records, variant, question + " Keep the answer concise.", answer)

    assistant_prompts = [
        ("Who are you?", "I am an AI assistant built on top of a GPT-style language model."),
        ("What can you do?", "I can answer questions, explain concepts, summarize text, and help with code."),
        ("How do you help with machine learning?", "I can explain ideas, review code, and suggest practical next steps."),
        ("Why are you not the same as ChatGPT?", "I am based on a much smaller local model and may be less capable and less stable."),
        ("How should I prompt you?", "Use short, direct instructions and include context when you want a better answer."),
    ]

    for question, answer in assistant_prompts:
        for variant in [
            "Answer the user's question briefly and clearly.",
            "Respond like a helpful assistant.",
            "Answer politely and directly.",
            "Give a concise assistant-style answer.",
            "Respond in one or two sentences.",
        ]:
            add_record(records, variant, question, answer)
            add_record(records, variant, question + " Keep it practical.", answer)

    qa_pairs = [
        ("What is supervised learning?", "Supervised learning trains a model on labeled examples."),
        ("What is unsupervised learning?", "Unsupervised learning finds patterns in unlabeled data."),
        ("What is reinforcement learning?", "Reinforcement learning trains an agent through rewards and penalties."),
        ("What is a token?", "A token is a small unit of text processed by a language model."),
        ("What is a context window?", "A context window is the amount of recent token history a model can attend to."),
        ("Why use validation data?", "Validation data helps estimate generalization and detect overfitting."),
        ("What is top-k sampling?", "Top-k sampling limits generation to the k highest-probability token choices."),
        ("What does temperature do?", "Temperature controls how random or sharp the next-token distribution becomes."),
        ("Why use pretraining?", "Pretraining gives the model broad language patterns before task-specific adaptation."),
        ("What is a checkpoint?", "A checkpoint is a saved snapshot of model weights and related training state."),
    ]

    for question, answer in qa_pairs:
        for variant in [
            "Answer as a concise tutor.",
            "Provide a short educational answer.",
            "Explain briefly.",
            "Respond clearly for a beginner.",
            "Give a direct answer.",
        ]:
            add_record(records, variant, question, answer)
            add_record(records, variant, question + " Answer in one sentence.", answer)

    while len(records) < 1000:
        idx = len(records)
        base = qa_pairs[idx % len(qa_pairs)]
        variant = [
            "Answer the question clearly and directly.",
            "Give a concise explanation.",
            "Respond like a helpful tutor.",
            "Provide a brief but accurate answer.",
            "Answer in plain language.",
        ][idx % 5]
        question, answer = base
        add_record(records, variant, f"{question} Example #{idx + 1}.", answer)

    return records[:1000]


def main():
    records = build_records()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {len(records)} records to {OUT_PATH}")


if __name__ == "__main__":
    main()
