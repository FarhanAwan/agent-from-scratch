# Day 11 results: one bank chat, five memory set-ups

Model: fake / fake-llm. Tokens are estimates; cost priced as claude-sonnet-5-5 (chat) + claude-haiku-5-5 (summaries).

## Six-turn chat (prompt tokens per turn)

| Memory | T1 | T2 | T3 | T4 | T5 | T6 | Summariser calls | Remembers dispute + card? | Cost per chat |
|---|---|---|---|---|---|---|---|---|---|
| Full history | 113 | 173 | 221 | 257 | 306 | 352 | 0 | yes | $0.00445 |
| Trim: last 2 turns | 113 | 173 | 221 | 183 | 182 | 190 | 0 | **no** | $0.00384 |
| Trim: 160-token budget | 113 | 173 | 221 | 183 | 232 | 228 | 0 | **no** | $0.00402 |
| Summary every turn (book) | 113 | 135 | 147 | 157 | 166 | 182 | 6 | yes | $0.00367 |
| Summary + last 2 turns | 113 | 173 | 221 | 219 | 232 | 252 | 4 | yes | $0.00418 |

## What the model was sent on turn 6

**Trim: last 2 turns** (190 tokens):

```
system: [chat prompt, 82 tokens, same on every call]
user: What do I need for a new cheque book?
assistant: Request it in the mobile app under Services, Cheque Book, or sign a request slip at your branch. It arrives in about 7 working days.
user: How much is the SMS alert fee?
assistant: SMS alerts cost PKR 200 per quarter plus tax. Switch them on in the app under Settings, Alerts.
user: Thanks. What was my dispute number, and for which card?
```

**Summary + last 2 turns** (252 tokens):

```
system: [chat prompt, 82 tokens, same on every call]
system: Summary of the earlier conversation: Customer: Ali Raza. Debit card ending 4421. Charged twice: PKR 8,500 at Imtiaz Mart, 12 Nov. Dispute DSP-1042 raised; refund within 10 working days. Answered: Saturday branch (Gulberg Main, 9-1).
user: What do I need for a new cheque book?
assistant: Request it in the mobile app under Services, Cheque Book, or sign a request slip at your branch. It arrives in about 7 working days.
user: How much is the SMS alert fee?
assistant: SMS alerts cost PKR 200 per quarter plus tax. Switch them on in the app under Settings, Alerts.
user: Thanks. What was my dispute number, and for which card?
```

## Scale test: 30 turns

| Memory | Prompt tokens on last turn | Total prompt tokens | Summariser calls | Remembers? | Cost per chat |
|---|---|---|---|---|---|
| Full history | 1376 | 22,542 | 0 | yes | $0.05277 |
| Trim: last 2 turns | 190 | 5,398 | 0 | **no** | $0.01860 |
| Trim: 160-token budget | 228 | 6,510 | 0 | **no** | $0.02082 |
| Summary every turn (book) | 182 | 5,156 | 30 | yes | $0.01957 |
| Summary + last 2 turns | 272 | 7,504 | 28 | yes | $0.02416 |

Rule-based summariser and scripted answers: the shape of the trade-off, not real model quality. Re-run with a real model before quoting numbers.
