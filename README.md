# Adaptive Reasoning App

A chat app that solves math, coding and logic problems with a fine-tuned Qwen2.5-Math-7B model, reviews its own answer, and explains the result in plain language. I built it as the live demo for my capstone project at North South University.

**Live demo:** https://miraz-rafi2002--adaptive-reasoning-demo-web.us-east.modal.run

The demo allows 10 questions a day and 180 in any 31 days, to keep the GPU cost inside Modal's free monthly credit.
It also checks the real Modal bill after each answer: the page closes at $24 of usage in a month, and `budget_guard.py` stops this app at $27 and everything on the account at $29.

## How long an answer takes

| Review passes | Usual time |
|---|---|
| 0 | about 1 minute |
| 1 or 2 | 1.5 to 2 minutes |
| 3 | 2 to 3 minutes |

The GPU turns off when nobody is using the app, so the first question takes about 1 minute longer. Times are from a small test of short problems, two questions per setting.

## How it works

1. The model writes a first solution.
2. It reviews that solution up to three times: another method, edge cases, and first principles.
3. It combines the passes into a final answer.
4. A smaller model, DeepSeek-R1-Distill-Qwen-1.5B, gets the question, the worked solution and the final answer, and explains the steps in plain language.

```text
Streamlit page  ->  Modal GPU worker (NVIDIA L4)
                    Qwen2.5-Math-7B + LoRA adapter
                    DeepSeek 1.5B for the explanation
```

Math and logic questions use the fine-tuned model. The adapter was trained on math, so requests to write or fix code use the same 7B model with the adapter switched off, which writes much better code.

In a small test, Python and logic questions worked well. Other languages and tricky "what does this print" questions are more likely to be wrong.

## Files

| File | Purpose |
|---|---|
| `demo.py`, `modal_web.py` | Public demo page and its Modal deployment |
| `budget.py`, `budget_guard.py` | Reads the Modal bill and stops the apps before the free credit runs out |
| `backend_api.py` | Loads the models and runs the reasoning steps |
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
