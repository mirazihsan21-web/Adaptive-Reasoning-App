# Adaptive Reasoning App

A chat app that solves math, coding and logic problems, reviews its own answer, and explains the result in plain language. Math and logic use a fine-tuned Qwen2.5-Math-7B model, and code uses Qwen2.5-Coder-7B. I built it as the live demo for my capstone project at North South University.

**Live demo:** https://miraz-rafi2002--adaptive-reasoning-demo-web.us-east.modal.run

The demo allows 3 questions per visit, 10 a day and 180 in any 31 days, to keep the GPU cost inside Modal's free monthly credit.
It also checks the real Modal bill after each answer: the page closes at $24 of usage in a month, and `budget_guard.py` stops this app at $27 and everything on the account at $29.

## How long an answer takes

| Review passes | Usual time |
|---|---|
| 0 | about 1 minute |
| 1 or 2 | 1.5 to 2 minutes |
| 3 | 2 to 3 minutes |

The GPU turns off when nobody is using the app, so the first question takes about 1 minute longer. The first code question adds about half a minute to load the code model. Times are from a small test of short problems, two questions per setting.

## How it works

1. The model writes a first solution.
2. It reviews that solution up to three times: another method, edge cases, and first principles.
3. It combines the passes into a final answer.
4. A smaller model, DeepSeek-R1-Distill-Qwen-1.5B, gets the question, the worked solution and the final answer, and explains the steps in plain language.

```text
Streamlit page  ->  Modal GPU worker (NVIDIA L4)
                    Qwen2.5-Math-7B + LoRA adapter
                    Qwen2.5-Coder-7B (4-bit) for code questions
                    DeepSeek 1.5B for the explanation
```

The fine-tuned model was trained on math and is not reliable with code. Questions that ask for code, or that contain code, go to `Qwen2.5-Coder-7B-Instruct` instead, which is not fine-tuned. It loads when the first code question comes in, and it also writes the explanation for code.

I tested the code model on 16 short questions, 4 times each: Python, JavaScript, C++, SQL and "what does this print". 63 of the 64 answers were right.

I also ran the full app 20 times while building it, on 16 different questions, mostly code with a few math and logic ones. 19 of the 20 answers were right. The miss was a Python question about a default list argument. These are small tests, so they don't say how it does on harder problems.

## Files

| File | Purpose |
|---|---|
| `demo.py`, `modal_web.py` | Public demo page and its Modal deployment |
| `budget.py`, `budget_guard.py` | Reads the Modal bill and stops the apps before the free credit runs out |
| `backend_api.py` | Loads the models and runs the reasoning steps |
| `answer_units.py`, `name_check.py` | Add units to the final answer and fix misspelled names |
| `modal_backend.py` | Runs the backend on a Modal GPU, with a token-protected API |
| `frontend.py` | Private Streamlit client for the token-protected API |
| `api_security.py` | Token checks |

## Deploy it

You need Python 3.11, a [Modal](https://modal.com) account and a LoRA adapter for `Qwen/Qwen2.5-Math-7B-Instruct` in `qwen2.5-rl-reasoning-adapter/`. Our trained adapter is not in this repo.

```bash
pip install -r requirements-deploy.txt
modal setup
modal secret create qwen-api-auth API_TOKEN=<a long random token>
modal run modal_backend.py::download_models
modal deploy budget_guard.py
modal deploy modal_backend.py
modal deploy modal_web.py
```

The GPU costs money while it runs. `DAILY_LIMIT` in `demo.py` caps how many questions visitors can ask each day.

## Limitations

- Answers can be wrong, even when they look confident.
- The reasoning shown is text the model generated. It may not reflect how the model reached its answer.
- One question runs at a time, so others wait in line.

## Credits

App by Md. Miraz Ihsan Chowdhury. The model was fine-tuned for a capstone project by Md. Miraz Ihsan Chowdhury and Abdus Samad Sunny, supervised by Dr. Mohammad Ashrafuzzaman Khan.
