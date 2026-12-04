# Base vs instruct: my results

> Rows with source `simulated` are hand-written typical behaviour, not model output.
> Pull the models and run again to replace them with real results.

| prompt | model | source | answered the request | stopped by itself | tokens | new questions it wrote | wrote the other speaker | output (first 60 chars) |
|---|---|---|---|---|---|---|---|---|
| faq | base | simulated | no, continued the text | no (hit limit) | 34 | 4 | no | How do I unblock my debit card? / How do I change my PIN? /  |
| faq | instruct | gemma4:latest | yes | yes | 497 | 0 | no | To block your debit card, the best and quickest way is usual |
| sql | base | simulated | no, continued the text | no (hit limit) | 44 | 0 | no | Write a SQL query that lists customers with no transactions. |
| sql | instruct | gemma4:latest | yes | yes | 395 | 0 | no | ```sql / SELECT  /     customer_id, -- Or customer_name, dep |
| tone | base | simulated | no, continued the text | no (hit limit) | 39 | 0 | yes | Customer: I have been with this bank for ten years. / Agent: |
| tone | instruct | gemma4:latest | yes | yes | 19 | 0 | no | Please provide more details about your loan and account so I |
| fewshot | base | simulated | yes | yes | 18 | 0 | no | Call the helpline on the back of your card or block it in th |
| fewshot | instruct | gemma4:latest | yes | yes | 37 | 0 | no | You can typically block your debit card by calling the custo |
