# Base vs instruct: my results

> Rows with source `simulated` are hand-written typical behaviour, not model output.
> Pull the models and run again to replace them with real results.

| prompt | model | source | answered the request | stopped by itself | tokens | new questions it wrote | wrote the other speaker | output (first 60 chars) |
|---|---|---|---|---|---|---|---|---|
| faq | base | simulated | no, continued the text | no (hit limit) | 34 | 4 | no | How do I unblock my debit card? / How do I change my PIN? /  |
| faq | instruct | simulated | yes | yes | 37 | 0 | no | You can block your debit card in the mobile app (Cards > Blo |
| sql | base | simulated | no, continued the text | no (hit limit) | 44 | 0 | no | Write a SQL query that lists customers with no transactions. |
| sql | instruct | simulated | yes | yes | 19 | 0 | no | SELECT TOP 5 customer_id, name, balance / FROM customers / O |
| tone | base | simulated | no, continued the text | no (hit limit) | 39 | 0 | yes | Customer: I have been with this bank for ten years. / Agent: |
| tone | instruct | simulated | yes | yes | 33 | 0 | no | I understand your concern, and I have passed your request to |
| fewshot | base | simulated | yes | yes | 18 | 0 | no | Call the helpline on the back of your card or block it in th |
| fewshot | instruct | simulated | yes | yes | 16 | 0 | no | You can block it in the mobile app or by calling the helplin |
